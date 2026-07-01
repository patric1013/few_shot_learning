from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader
from tqdm import tqdm

from .artifacts import save_config, save_label_map, save_projector, save_prototypes
from .data import BalancedBatchSampler, ImageDataset, TwoCropDataset, class_counts, scan_dataset
from .embedding import extract_embeddings
from .losses import SupConLoss
from .metrics import compute_prototypes, confusion_matrix, evaluate_leave_one_out, evaluate_train_test, per_class_report
from .models import DinoEncoder, ProjectorConfig, build_classifier, build_projector, resolve_model_name
from .transforms import build_eval_transform, build_train_transform
from .utils import ensure_dir, select_device, set_seed, write_json
from .viz import plot_confusion_matrix, plot_embeddings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run stratified k-fold train/test evaluation.")
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--model", default="dinov2_vits14")
    parser.add_argument("--pooling", default="cls", choices=["cls", "mean", "cls_mean", "cls_topk_attn"])
    parser.add_argument("--topk_patches", type=int, default=8)
    parser.add_argument("--out_dir", default="artifacts_5fold")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max_folds", type=int, default=None)
    parser.add_argument("--train_val_only", action="store_true")
    parser.add_argument("--train_val_folds", type=int, default=None)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--train_crop_scale_min", type=float, default=0.92)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--samples_per_class", type=int, default=4)
    parser.add_argument("--batches_per_epoch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone_lr", type=float, default=1e-5)
    parser.add_argument("--unfreeze_last_layers", type=int, default=0)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--supcon_weight", type=float, default=1.0)
    parser.add_argument("--ce_weight", type=float, default=0.0)
    parser.add_argument("--classifier_only", action="store_true")
    parser.add_argument("--classifier_head", default="linear", choices=["linear", "arcface", "cosface"])
    parser.add_argument("--arcface_s", type=float, default=30.0)
    parser.add_argument("--arcface_m", type=float, default=0.2)
    parser.add_argument("--cosface_s", type=float, default=30.0)
    parser.add_argument("--cosface_m", type=float, default=0.2)
    parser.add_argument("--classifier_val_fraction", type=float, default=0.0)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _mean_std(values: list[float]) -> dict[str, float]:
    array = np.array(values, dtype=np.float64)
    return {"mean": float(array.mean()), "std": float(array.std(ddof=0))}


def _trainable_encoder_state(encoder: DinoEncoder) -> dict[str, torch.Tensor]:
    trainable_names = {name for name, parameter in encoder.named_parameters() if parameter.requires_grad}
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in encoder.state_dict().items()
        if name in trainable_names
    }


def _classifier_head_kwargs(args: argparse.Namespace) -> dict:
    if args.classifier_head == "cosface":
        return {"head_type": args.classifier_head, "scale": args.cosface_s, "margin": args.cosface_m}
    return {"head_type": args.classifier_head, "scale": args.arcface_s, "margin": args.arcface_m}


def _classifier_metadata(args: argparse.Namespace) -> dict:
    metadata = {"classifier_head": args.classifier_head}
    if args.classifier_head == "arcface":
        metadata.update({"arcface_s": args.arcface_s, "arcface_m": args.arcface_m})
    elif args.classifier_head == "cosface":
        metadata.update({"cosface_s": args.cosface_s, "cosface_m": args.cosface_m})
    return metadata


def _split_classifier_validation(records, val_fraction: float, seed: int):
    if val_fraction <= 0:
        return records, None
    if val_fraction >= 1:
        raise ValueError("validation fraction must be less than 1.0")

    labels = np.array([record.label_idx for record in records], dtype=np.int64)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(labels)), labels))
    train_records = [records[int(index)] for index in train_idx]
    val_records = [records[int(index)] for index in val_idx]
    return train_records, val_records


def _classifier_report(
    classifier: torch.nn.Module,
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    device: torch.device,
    batch_size: int,
) -> dict:
    classifier.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(embeddings), batch_size):
            batch = torch.from_numpy(embeddings[start : start + batch_size]).float().to(device)
            logits = classifier(batch)
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    predicted_labels = np.concatenate(predictions, axis=0) if predictions else np.array([], dtype=np.int64)
    matrix = confusion_matrix(labels, predicted_labels, len(class_names))
    return {
        "accuracy": float(np.mean(predicted_labels == labels)),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class_report(matrix, class_names),
    }


def _classifier_image_report(
    *,
    encoder: DinoEncoder,
    classifier: torch.nn.Module,
    records,
    transform,
    class_names: list[str],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    desc: str,
) -> dict:
    dataset = ImageDataset(records, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    encoder.eval()
    classifier.eval()
    predictions = []
    labels_all = []
    with torch.no_grad():
        for images, labels, _ in tqdm(loader, desc=desc):
            images = images.to(device)
            logits = classifier(encoder(images))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            labels_all.append(labels.numpy())
    predicted_labels = np.concatenate(predictions, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    matrix = confusion_matrix(labels, predicted_labels, len(class_names))
    return {
        "accuracy": float(np.mean(predicted_labels == labels)),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class_report(matrix, class_names),
    }


def _train_classifier_for_fold(
    *,
    encoder: DinoEncoder,
    train_records,
    selection_records,
    selection_name: str,
    class_names: list[str],
    eval_transform,
    train_transform,
    device: torch.device,
    args: argparse.Namespace,
    fold_dir: Path,
) -> tuple[torch.nn.Module, dict]:
    if args.unfreeze_last_layers > 0:
        encoder.train()
    else:
        encoder.eval()
    classifier = build_classifier(
        encoder.output_dim,
        len(class_names),
        **_classifier_head_kwargs(args),
    ).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    param_groups = [{"params": classifier.parameters(), "lr": args.lr}]
    trainable_backbone_parameters = encoder.trainable_parameters()
    if trainable_backbone_parameters:
        param_groups.append({"params": trainable_backbone_parameters, "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    loader = DataLoader(
        ImageDataset(train_records, train_transform),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        classifier.train()
        if args.unfreeze_last_layers > 0:
            encoder.train()
        else:
            encoder.eval()
        losses = []
        for images, batch_labels, _ in tqdm(loader, desc=f"classifier epoch {epoch:03d}", leave=False):
            images = images.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            if args.unfreeze_last_layers > 0:
                features = encoder(images)
            else:
                with torch.no_grad():
                    features = encoder(images)
            logits = classifier(features, batch_labels)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        mean_loss = float(np.mean(losses)) if losses else 0.0
        row = {"epoch": epoch, "loss": mean_loss}
        should_eval = epoch == 1 or epoch % args.eval_interval == 0 or epoch == args.epochs
        if should_eval:
            selection_result = _classifier_image_report(
                encoder=encoder,
                classifier=classifier,
                records=selection_records,
                transform=eval_transform,
                class_names=class_names,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                desc=f"classifier eval epoch {epoch:03d}",
            )
            score = selection_result["accuracy"]
            row.update({f"classifier_{selection_name}_accuracy": score, "score": score})
            print(f"Epoch {epoch:03d} loss={mean_loss:.4f} classifier_{selection_name}={score:.4f}")
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    "classifier": {k: v.detach().cpu().clone() for k, v in classifier.state_dict().items()},
                    "encoder": _trainable_encoder_state(encoder) if args.unfreeze_last_layers > 0 else None,
                }
        else:
            print(f"Epoch {epoch:03d} loss={mean_loss:.4f}")

        history.append(row)
        if best_state is not None and epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}")
            break

    if best_state is not None:
        classifier.load_state_dict(best_state["classifier"])
        if best_state["encoder"] is not None:
            encoder.load_state_dict(best_state["encoder"], strict=False)

    write_json(fold_dir / "training_history.json", history)
    return classifier, {
        "best_epoch": best_epoch,
        "best_score": best_score,
        "selection_name": selection_name,
        "history": history,
    }


def _train_projector_for_fold(
    *,
    encoder: DinoEncoder,
    train_records,
    class_names: list[str],
    eval_transform,
    train_transform,
    device: torch.device,
    args: argparse.Namespace,
    fold_dir: Path,
    fold_seed: int,
) -> tuple[torch.nn.Module, ProjectorConfig, torch.nn.Module | None, dict]:
    if args.supcon_weight == 0.0 and args.ce_weight == 0.0:
        raise ValueError("At least one of supcon_weight or ce_weight must be positive")

    labels_list = [record.label_idx for record in train_records]
    projector_config = ProjectorConfig(
        input_dim=encoder.output_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.embedding_dim,
        dropout=args.dropout,
    )
    projector = build_projector(projector_config).to(device)
    classifier = (
        build_classifier(
            args.embedding_dim,
            len(class_names),
            **_classifier_head_kwargs(args),
        ).to(device)
        if args.ce_weight > 0
        else None
    )
    supcon_criterion = SupConLoss(temperature=args.temperature)
    ce_criterion = torch.nn.CrossEntropyLoss()
    trainable_parameters = list(projector.parameters())
    if classifier is not None:
        trainable_parameters.extend(classifier.parameters())
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr, weight_decay=args.weight_decay)

    classes_per_batch = min(len(class_names), max(2, args.batch_size // args.samples_per_class))
    sampler = BalancedBatchSampler(
        labels_list,
        classes_per_batch=classes_per_batch,
        samples_per_class=args.samples_per_class,
        batches_per_epoch=args.batches_per_epoch,
        seed=fold_seed,
    )
    loader = DataLoader(
        TwoCropDataset(train_records, train_transform),
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    _, train_labels, _ = extract_embeddings(
        train_records,
        eval_transform,
        encoder,
        device,
        projector=None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        desc="fold train labels",
    )

    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        projector.train()
        if classifier is not None:
            classifier.train()
        losses = []
        supcon_losses = []
        ce_losses = []
        for view_a, view_b, batch_labels, _ in tqdm(loader, desc=f"fold epoch {epoch:03d}", leave=False):
            batch_labels = batch_labels.to(device)
            images = torch.cat([view_a, view_b], dim=0).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                features = encoder(images)
            projected_flat = projector(features)
            projected = torch.stack(projected_flat.chunk(2, dim=0), dim=1)
            loss = torch.zeros((), device=device)
            if args.supcon_weight > 0:
                supcon_loss = supcon_criterion(projected, batch_labels)
                loss = loss + args.supcon_weight * supcon_loss
                supcon_losses.append(float(supcon_loss.detach().cpu().item()))
            if classifier is not None and args.ce_weight > 0:
                ce_targets = batch_labels.repeat(2)
                logits = classifier(projected_flat, ce_targets)
                ce_loss = ce_criterion(logits, ce_targets)
                loss = loss + args.ce_weight * ce_loss
                ce_losses.append(float(ce_loss.detach().cpu().item()))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        mean_loss = float(np.mean(losses)) if losses else 0.0
        row = {"epoch": epoch, "loss": mean_loss}
        if supcon_losses:
            row["supcon_loss"] = float(np.mean(supcon_losses))
        if ce_losses:
            row["ce_loss"] = float(np.mean(ce_losses))
        should_eval = epoch == 1 or epoch % args.eval_interval == 0 or epoch == args.epochs
        if should_eval:
            train_projected, _, _ = extract_embeddings(
                train_records,
                eval_transform,
                encoder,
                device,
                projector=projector,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                desc=f"fold eval epoch {epoch:03d}",
            )
            train_result = evaluate_leave_one_out(train_projected, train_labels, class_names)
            margin = train_result.distances["margin_nearest_between_minus_within"]
            score = train_result.accuracy + 0.01 * margin
            row.update({"train_loo_accuracy": train_result.accuracy, "margin": margin, "score": score})
            classifier_train_accuracy = None
            if classifier is not None:
                classifier_train = _classifier_report(
                    classifier,
                    train_projected,
                    train_labels,
                    class_names,
                    device,
                    args.batch_size,
                )
                classifier_train_accuracy = classifier_train["accuracy"]
                score = classifier_train_accuracy + 0.01 * train_result.accuracy
                row.update({"classifier_train_accuracy": classifier_train_accuracy, "score": score})
            print(
                f"Epoch {epoch:03d} loss={mean_loss:.4f} "
                f"train_loo={train_result.accuracy:.4f} margin={margin:.4f}"
                + (f" classifier_train={classifier_train_accuracy:.4f}" if classifier_train_accuracy is not None else "")
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    "projector": {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()},
                    "classifier": (
                        {k: v.detach().cpu().clone() for k, v in classifier.state_dict().items()}
                        if classifier is not None
                        else None
                    ),
                }
        else:
            print(f"Epoch {epoch:03d} loss={mean_loss:.4f}")

        history.append(row)
        if best_state is not None and epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}")
            break

    if best_state is not None:
        projector.load_state_dict(best_state["projector"])
        if classifier is not None and best_state["classifier"] is not None:
            classifier.load_state_dict(best_state["classifier"])

    write_json(fold_dir / "training_history.json", history)
    return projector, projector_config, classifier, {"best_epoch": best_epoch, "history": history}


def run_train_val(args: argparse.Namespace, out_dir: Path, device: torch.device, records, class_names: list[str]) -> None:
    if not args.classifier_only:
        raise ValueError("train_val_only currently supports classifier_only training")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")

    start = time.time()
    train_records, val_records = _split_classifier_validation(records, args.val_fraction, args.seed)
    if val_records is None:
        raise ValueError("train_val_only requires a non-zero validation split")

    eval_transform = build_eval_transform(args.image_size)
    train_transform = build_train_transform(args.image_size, crop_scale_min=args.train_crop_scale_min)
    encoder = DinoEncoder(
        args.model,
        pooling=args.pooling,
        trainable_layers=args.unfreeze_last_layers,
        topk_patches=args.topk_patches,
    ).to(device)

    print(
        f"\n===== Train/Val split: train={len(train_records)} val={len(val_records)} "
        "early_stop=classifier_val_accuracy ====="
    )
    classifier, train_info = _train_classifier_for_fold(
        encoder=encoder,
        train_records=train_records,
        selection_records=val_records,
        selection_name="val",
        class_names=class_names,
        eval_transform=eval_transform,
        train_transform=train_transform,
        device=device,
        args=args,
        fold_dir=out_dir,
    )
    val_result = _classifier_image_report(
        encoder=encoder,
        classifier=classifier,
        records=val_records,
        transform=eval_transform,
        class_names=class_names,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        desc="classifier val",
    )
    torch.save(
        {
            "state_dict": classifier.state_dict(),
            "encoder_trainable_state_dict": (
                _trainable_encoder_state(encoder) if args.unfreeze_last_layers > 0 else None
            ),
            "input_dim": encoder.output_dim,
            "num_classes": len(class_names),
            "model_name": args.model,
            "pooling": args.pooling,
            "topk_patches": args.topk_patches,
            "classifier_only": True,
            "train_val_only": True,
            "unfreeze_last_layers": args.unfreeze_last_layers,
            **_classifier_metadata(args),
        },
        out_dir / "classifier.pt",
    )
    write_json(out_dir / "train_paths.json", [str(record.path) for record in train_records])
    write_json(out_dir / "val_paths.json", [str(record.path) for record in val_records])
    plot_confusion_matrix(
        np.array(val_result["confusion_matrix"]),
        class_names,
        out_dir / "classifier_val_confusion_matrix.png",
    )

    metrics = {
        "mode": "train_val_only",
        "train_size": len(train_records),
        "val_size": len(val_records),
        "best_epoch": train_info["best_epoch"],
        "best_score": train_info["best_score"],
        "early_stop_metric": "classifier_val_accuracy",
        "classifier_val": val_result,
        "runtime_seconds": time.time() - start,
    }
    summary = {
        "mode": "train_val_only",
        "data_dir": str(Path(args.data_dir).resolve()),
        "model": args.model,
            "hf_model": resolve_model_name(args.model),
            "pooling": args.pooling,
            "topk_patches": args.topk_patches,
            "seed": args.seed,
            "val_fraction": args.val_fraction,
            "encoder_frozen": args.unfreeze_last_layers == 0,
            "unfreeze_last_layers": args.unfreeze_last_layers,
            **_classifier_metadata(args),
            "classifier_val_accuracy": val_result["accuracy"],
        "detail": metrics,
        "runtime_seconds": time.time() - start,
    }
    write_json(out_dir / "metrics.json", metrics)
    write_json(out_dir / "train_val_summary.json", summary)
    save_config(
        out_dir / "config.yaml",
        {
            "data_dir": str(Path(args.data_dir).resolve()),
            "model": args.model,
            "hf_model": resolve_model_name(args.model),
            "pooling": args.pooling,
            "topk_patches": args.topk_patches,
            "mode": "train_val_only",
            "seed": args.seed,
            "image_size": args.image_size,
            "training": {
                "epochs_requested": args.epochs,
                "patience": args.patience,
                "eval_interval": args.eval_interval,
                "train_crop_scale_min": args.train_crop_scale_min,
                "lr": args.lr,
                "backbone_lr": args.backbone_lr,
                "unfreeze_last_layers": args.unfreeze_last_layers,
                "weight_decay": args.weight_decay,
                "classifier_only": args.classifier_only,
                **_classifier_metadata(args),
                "val_fraction": args.val_fraction,
            },
        },
    )
    print("\n===== Train/Val summary =====")
    print(f"Classifier val accuracy: {val_result['accuracy']:.4f}")
    print(f"Saved train/val artifacts to: {out_dir}")


def run_train_val_kfold(args: argparse.Namespace, out_dir: Path, device: torch.device, records, class_names: list[str]) -> None:
    if not args.classifier_only:
        raise ValueError("train_val_folds currently supports classifier_only training")
    if args.train_val_folds is None or args.train_val_folds < 2:
        raise ValueError("train_val_folds must be at least 2")

    start = time.time()
    labels = np.array([record.label_idx for record in records], dtype=np.int64)
    splitter = StratifiedKFold(n_splits=args.train_val_folds, shuffle=True, random_state=args.seed)
    eval_transform = build_eval_transform(args.image_size)
    train_transform = build_train_transform(args.image_size, crop_scale_min=args.train_crop_scale_min)

    fold_reports = []
    splits_for_json = []

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels), start=1):
        if args.max_folds is not None and fold_idx > args.max_folds:
            break

        fold_start = time.time()
        fold_dir = ensure_dir(out_dir / f"fold_{fold_idx}")
        train_records = [records[int(index)] for index in train_idx]
        val_records = [records[int(index)] for index in val_idx]
        encoder = DinoEncoder(
            args.model,
            pooling=args.pooling,
            trainable_layers=args.unfreeze_last_layers,
            topk_patches=args.topk_patches,
        ).to(device)

        print(
            f"\n===== Train/Val Fold {fold_idx}/{args.train_val_folds}: "
            f"train={len(train_records)} val={len(val_records)} "
            "early_stop=classifier_val_accuracy ====="
        )
        classifier, train_info = _train_classifier_for_fold(
            encoder=encoder,
            train_records=train_records,
            selection_records=val_records,
            selection_name="val",
            class_names=class_names,
            eval_transform=eval_transform,
            train_transform=train_transform,
            device=device,
            args=args,
            fold_dir=fold_dir,
        )
        val_result = _classifier_image_report(
            encoder=encoder,
            classifier=classifier,
            records=val_records,
            transform=eval_transform,
            class_names=class_names,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            desc=f"fold {fold_idx} classifier val",
        )
        torch.save(
            {
                "state_dict": classifier.state_dict(),
                "encoder_trainable_state_dict": (
                    _trainable_encoder_state(encoder) if args.unfreeze_last_layers > 0 else None
                ),
                "input_dim": encoder.output_dim,
                "num_classes": len(class_names),
                "model_name": args.model,
                "pooling": args.pooling,
                "topk_patches": args.topk_patches,
                "classifier_only": True,
                "train_val_only": True,
                "train_val_folds": args.train_val_folds,
                "unfreeze_last_layers": args.unfreeze_last_layers,
                **_classifier_metadata(args),
            },
            fold_dir / "classifier.pt",
        )
        write_json(fold_dir / "train_paths.json", [str(record.path) for record in train_records])
        write_json(fold_dir / "val_paths.json", [str(record.path) for record in val_records])
        plot_confusion_matrix(
            np.array(val_result["confusion_matrix"]),
            class_names,
            fold_dir / "classifier_val_confusion_matrix.png",
        )
        fold_report = {
            "fold": fold_idx,
            "train_size": len(train_records),
            "val_size": len(val_records),
            "best_epoch": train_info["best_epoch"],
            "best_score": train_info["best_score"],
            "early_stop_metric": "classifier_val_accuracy",
            "classifier_val": val_result,
            "runtime_seconds": time.time() - fold_start,
        }
        write_json(fold_dir / "metrics.json", fold_report)
        fold_reports.append(fold_report)
        splits_for_json.append(
            {
                "fold": fold_idx,
                "train": [str(record.path) for record in train_records],
                "val": [str(record.path) for record in val_records],
            }
        )
        print(f"Fold {fold_idx} classifier val accuracy: {val_result['accuracy']:.4f}")
        del encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()

    val_accuracies = [report["classifier_val"]["accuracy"] for report in fold_reports]
    summary = {
        "mode": "train_val_kfold",
        "data_dir": str(Path(args.data_dir).resolve()),
        "model": args.model,
        "hf_model": resolve_model_name(args.model),
        "pooling": args.pooling,
        "topk_patches": args.topk_patches,
        "folds": args.train_val_folds,
        "completed_folds": len(fold_reports),
        "seed": args.seed,
        "encoder_frozen": args.unfreeze_last_layers == 0,
        "unfreeze_last_layers": args.unfreeze_last_layers,
        **_classifier_metadata(args),
        "classifier_val_accuracy": _mean_std(val_accuracies),
        "folds_detail": fold_reports,
        "runtime_seconds": time.time() - start,
    }
    write_json(out_dir / "fold_splits.json", splits_for_json)
    write_json(out_dir / "train_val_5fold_summary.json", summary)
    save_config(
        out_dir / "config.yaml",
        {
            "data_dir": str(Path(args.data_dir).resolve()),
            "model": args.model,
            "hf_model": resolve_model_name(args.model),
            "pooling": args.pooling,
            "topk_patches": args.topk_patches,
            "mode": "train_val_kfold",
            "folds": args.train_val_folds,
            "completed_folds": len(fold_reports),
            "seed": args.seed,
            "image_size": args.image_size,
            "training": {
                "epochs_requested": args.epochs,
                "patience": args.patience,
                "eval_interval": args.eval_interval,
                "train_crop_scale_min": args.train_crop_scale_min,
                "lr": args.lr,
                "backbone_lr": args.backbone_lr,
                "unfreeze_last_layers": args.unfreeze_last_layers,
                "weight_decay": args.weight_decay,
                "classifier_only": args.classifier_only,
                **_classifier_metadata(args),
            },
        },
    )
    print("\n===== Train/Val 5-fold summary =====")
    print(
        "Classifier val accuracy: "
        f"{summary['classifier_val_accuracy']['mean']:.4f} +/- "
        f"{summary['classifier_val_accuracy']['std']:.4f}"
    )
    print(f"Saved train/val 5-fold artifacts to: {out_dir}")


def run_cross_validation(args: argparse.Namespace) -> None:
    start = time.time()
    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    device = select_device(args.device)

    records, class_names = scan_dataset(args.data_dir)
    counts = class_counts(records, class_names)
    required_folds = args.train_val_folds if args.train_val_only and args.train_val_folds is not None else args.folds
    if min(counts.values()) < required_folds:
        raise ValueError("Each class must have at least as many images as folds")

    save_label_map(out_dir, class_names)
    write_json(out_dir / "dataset_summary.json", {"num_images": len(records), "class_counts": counts})
    print(f"Loaded {len(records)} images from {len(class_names)} classes")
    print(f"Class counts: {counts}")

    if args.train_val_only:
        print(f"Using stratified train/val split on device: {device}")
        if args.train_val_folds is not None:
            run_train_val_kfold(args, out_dir, device, records, class_names)
            return
        run_train_val(args, out_dir, device, records, class_names)
        return

    print(f"Using {args.folds}-fold stratified CV on device: {device}")

    labels = np.array([record.label_idx for record in records], dtype=np.int64)
    paths = np.array([str(record.path) for record in records])
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    shared_encoder = None
    if args.unfreeze_last_layers == 0:
        shared_encoder = DinoEncoder(args.model, pooling=args.pooling, topk_patches=args.topk_patches).to(device)
    eval_transform = build_eval_transform(args.image_size)
    train_transform = build_train_transform(args.image_size, crop_scale_min=args.train_crop_scale_min)

    fold_reports = []
    splits_for_json = []
    raw_accuracies = []
    projected_accuracies = []

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels), start=1):
        if args.max_folds is not None and fold_idx > args.max_folds:
            break

        fold_start = time.time()
        fold_dir = ensure_dir(out_dir / f"fold_{fold_idx}")
        train_records = [records[int(i)] for i in train_idx]
        test_records = [records[int(i)] for i in test_idx]
        fold_seed = args.seed + fold_idx
        encoder = shared_encoder
        if encoder is None:
            encoder = DinoEncoder(
                args.model,
                pooling=args.pooling,
                trainable_layers=args.unfreeze_last_layers,
                topk_patches=args.topk_patches,
            ).to(device)
        print(f"\n===== Fold {fold_idx}/{args.folds}: train={len(train_records)} test={len(test_records)} =====")

        splits_for_json.append(
            {
                "fold": fold_idx,
                "train": paths[train_idx].tolist(),
                "test": paths[test_idx].tolist(),
            }
        )

        train_raw, train_labels, train_paths = extract_embeddings(
            train_records,
            eval_transform,
            encoder,
            device,
            projector=None,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            desc=f"fold {fold_idx} raw train",
        )
        test_raw, test_labels, test_paths = extract_embeddings(
            test_records,
            eval_transform,
            encoder,
            device,
            projector=None,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            desc=f"fold {fold_idx} raw test",
        )
        raw_result = evaluate_train_test(train_raw, train_labels, test_raw, test_labels, class_names)
        raw_accuracies.append(raw_result.accuracy)
        print(f"Fold {fold_idx} raw DINOv2 test accuracy: {raw_result.accuracy:.4f}")

        if args.classifier_only:
            classifier_train_records, classifier_val_records = _split_classifier_validation(
                train_records,
                args.classifier_val_fraction,
                fold_seed,
            )
            selection_records = classifier_val_records if classifier_val_records is not None else classifier_train_records
            selection_name = "val" if classifier_val_records is not None else "train"
            classifier_val_size = len(classifier_val_records) if classifier_val_records is not None else 0
            if classifier_val_records is not None:
                splits_for_json[-1]["classifier_train"] = [str(record.path) for record in classifier_train_records]
                splits_for_json[-1]["classifier_val"] = [str(record.path) for record in classifier_val_records]
            print(
                f"Fold {fold_idx} classifier split: "
                f"train={len(classifier_train_records)} val={classifier_val_size} "
                f"early_stop=classifier_{selection_name}_accuracy"
            )
            classifier, train_info = _train_classifier_for_fold(
                encoder=encoder,
                train_records=classifier_train_records,
                selection_records=selection_records,
                selection_name=selection_name,
                class_names=class_names,
                eval_transform=eval_transform,
                train_transform=train_transform,
                device=device,
                args=args,
                fold_dir=fold_dir,
            )
            classifier_result = _classifier_image_report(
                encoder=encoder,
                classifier=classifier,
                records=test_records,
                transform=eval_transform,
                class_names=class_names,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                desc=f"fold {fold_idx} classifier test",
            )
            torch.save(
                {
                    "state_dict": classifier.state_dict(),
                    "encoder_trainable_state_dict": (
                        _trainable_encoder_state(encoder) if args.unfreeze_last_layers > 0 else None
                    ),
                    "input_dim": encoder.output_dim,
                    "num_classes": len(class_names),
                    "model_name": args.model,
                    "pooling": args.pooling,
                    "topk_patches": args.topk_patches,
                    "classifier_only": True,
                    "unfreeze_last_layers": args.unfreeze_last_layers,
                    **_classifier_metadata(args),
                },
                fold_dir / "classifier.pt",
            )
            write_json(fold_dir / "train_paths.json", train_paths)
            write_json(fold_dir / "classifier_train_paths.json", [str(record.path) for record in classifier_train_records])
            if classifier_val_records is not None:
                write_json(fold_dir / "classifier_val_paths.json", [str(record.path) for record in classifier_val_records])
            write_json(fold_dir / "test_paths.json", test_paths)
            plot_confusion_matrix(raw_result.confusion_matrix, class_names, fold_dir / "baseline_raw_test_confusion_matrix.png")
            plot_confusion_matrix(
                np.array(classifier_result["confusion_matrix"]),
                class_names,
                fold_dir / "classifier_test_confusion_matrix.png",
            )
            fold_report = {
                "fold": fold_idx,
                "train_size": len(train_records),
                "classifier_train_size": len(classifier_train_records),
                "classifier_val_size": classifier_val_size,
                "test_size": len(test_records),
                "best_epoch": train_info["best_epoch"],
                "best_score": train_info["best_score"],
                "early_stop_metric": f"classifier_{selection_name}_accuracy",
                "raw_test": raw_result.to_jsonable(),
                "projected_test": None,
                "classifier_test": classifier_result,
                "runtime_seconds": time.time() - fold_start,
            }
            write_json(fold_dir / "metrics.json", fold_report)
            fold_reports.append(fold_report)
            print(f"Fold {fold_idx} classifier test accuracy: {classifier_result['accuracy']:.4f}")
            if shared_encoder is None:
                del encoder
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            continue

        projector, projector_config, classifier, train_info = _train_projector_for_fold(
            encoder=encoder,
            train_records=train_records,
            class_names=class_names,
            eval_transform=eval_transform,
            train_transform=train_transform,
            device=device,
            args=args,
            fold_dir=fold_dir,
            fold_seed=fold_seed,
        )

        train_projected, _, _ = extract_embeddings(
            train_records,
            eval_transform,
            encoder,
            device,
            projector=projector,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            desc=f"fold {fold_idx} projected train",
        )
        test_projected, _, _ = extract_embeddings(
            test_records,
            eval_transform,
            encoder,
            device,
            projector=projector,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            desc=f"fold {fold_idx} projected test",
        )
        projected_result = evaluate_train_test(train_projected, train_labels, test_projected, test_labels, class_names)
        projected_accuracies.append(projected_result.accuracy)
        classifier_result = None
        if classifier is not None:
            classifier_result = _classifier_report(
                classifier,
                test_projected,
                test_labels,
                class_names,
                device,
                args.batch_size,
            )
        prototypes, prototype_class_ids = compute_prototypes(train_projected, train_labels)
        if not np.array_equal(prototype_class_ids, np.arange(len(class_names))):
            raise RuntimeError("Prototype class order does not match label map")

        save_projector(fold_dir / "projector.pt", projector, projector_config, args.model)
        if classifier is not None:
            torch.save(
                {
                    "state_dict": classifier.state_dict(),
                    "input_dim": args.embedding_dim,
                    "num_classes": len(class_names),
                    "model_name": args.model,
                    "pooling": args.pooling,
                    "topk_patches": args.topk_patches,
                    **_classifier_metadata(args),
                },
                fold_dir / "classifier.pt",
            )
        save_prototypes(fold_dir / "prototypes.npy", prototypes)
        np.save(fold_dir / "train_embeddings.npy", train_projected)
        np.save(fold_dir / "train_labels.npy", train_labels)
        np.save(fold_dir / "test_embeddings.npy", test_projected)
        np.save(fold_dir / "test_labels.npy", test_labels)
        write_json(fold_dir / "train_paths.json", train_paths)
        write_json(fold_dir / "test_paths.json", test_paths)
        plot_confusion_matrix(raw_result.confusion_matrix, class_names, fold_dir / "baseline_raw_test_confusion_matrix.png")
        plot_confusion_matrix(projected_result.confusion_matrix, class_names, fold_dir / "projected_test_confusion_matrix.png")
        if classifier_result is not None:
            plot_confusion_matrix(
                np.array(classifier_result["confusion_matrix"]),
                class_names,
                fold_dir / "classifier_test_confusion_matrix.png",
            )
        plot_embeddings(
            np.concatenate([train_projected, test_projected], axis=0),
            np.concatenate([train_labels, test_labels], axis=0),
            class_names,
            fold_dir / "projected_train_test_embeddings.png",
            f"Fold {fold_idx} SupCon Train+Test Embeddings",
            args.seed,
        )

        fold_report = {
            "fold": fold_idx,
            "train_size": len(train_records),
            "test_size": len(test_records),
            "best_epoch": train_info["best_epoch"],
            "raw_test": raw_result.to_jsonable(),
            "projected_test": projected_result.to_jsonable(),
            "classifier_test": classifier_result,
            "runtime_seconds": time.time() - fold_start,
        }
        write_json(fold_dir / "metrics.json", fold_report)
        fold_reports.append(fold_report)
        print(f"Fold {fold_idx} SupCon projected test accuracy: {projected_result.accuracy:.4f}")
        if classifier_result is not None:
            print(f"Fold {fold_idx} classifier test accuracy: {classifier_result['accuracy']:.4f}")
        if shared_encoder is None:
            del encoder
            if device.type == "cuda":
                torch.cuda.empty_cache()

    write_json(out_dir / "fold_splits.json", splits_for_json)
    summary = {
        "data_dir": str(Path(args.data_dir).resolve()),
        "model": args.model,
        "hf_model": resolve_model_name(args.model),
        "pooling": args.pooling,
        "topk_patches": args.topk_patches,
        "folds": args.folds,
        "completed_folds": len(fold_reports),
        "seed": args.seed,
        "encoder_frozen": args.unfreeze_last_layers == 0,
        "unfreeze_last_layers": args.unfreeze_last_layers,
        "classifier_val_fraction": args.classifier_val_fraction,
        **_classifier_metadata(args),
        "closed_set": True,
        "raw_test_accuracy": _mean_std(raw_accuracies),
        "projected_test_accuracy": _mean_std(projected_accuracies) if projected_accuracies else None,
        "classifier_test_accuracy": _mean_std(
            [report["classifier_test"]["accuracy"] for report in fold_reports if report["classifier_test"] is not None]
        )
        if any(report["classifier_test"] is not None for report in fold_reports)
        else None,
        "folds_detail": fold_reports,
        "runtime_seconds": time.time() - start,
    }
    write_json(out_dir / "cross_validation_summary.json", summary)
    save_config(
        out_dir / "config.yaml",
        {
            "data_dir": str(Path(args.data_dir).resolve()),
            "model": args.model,
            "hf_model": resolve_model_name(args.model),
            "pooling": args.pooling,
            "topk_patches": args.topk_patches,
            "folds": args.folds,
            "completed_folds": len(fold_reports),
            "seed": args.seed,
            "image_size": args.image_size,
            "projector": {
                "hidden_dim": args.hidden_dim,
                "output_dim": args.embedding_dim,
                "dropout": args.dropout,
            },
            "training": {
                "epochs_requested": args.epochs,
                "batches_per_epoch": args.batches_per_epoch,
                "patience": args.patience,
                "eval_interval": args.eval_interval,
                "train_crop_scale_min": args.train_crop_scale_min,
                "lr": args.lr,
                "backbone_lr": args.backbone_lr,
                "unfreeze_last_layers": args.unfreeze_last_layers,
                "weight_decay": args.weight_decay,
                "temperature": args.temperature,
                "supcon_weight": args.supcon_weight,
                "ce_weight": args.ce_weight,
                "classifier_only": args.classifier_only,
                **_classifier_metadata(args),
                "classifier_val_fraction": args.classifier_val_fraction,
            },
        },
    )
    print("\n===== 5-fold summary =====")
    print(f"Raw DINOv2 test accuracy: {summary['raw_test_accuracy']['mean']:.4f} +/- {summary['raw_test_accuracy']['std']:.4f}")
    if summary["projected_test_accuracy"] is not None:
        print(
            "SupCon projected test accuracy: "
            f"{summary['projected_test_accuracy']['mean']:.4f} +/- {summary['projected_test_accuracy']['std']:.4f}"
        )
    if summary["classifier_test_accuracy"] is not None:
        print(
            "Classifier test accuracy: "
            f"{summary['classifier_test_accuracy']['mean']:.4f} +/- {summary['classifier_test_accuracy']['std']:.4f}"
        )
    print(f"Saved cross-validation artifacts to: {out_dir}")


def main() -> None:
    parser = build_parser()
    run_cross_validation(parser.parse_args())
