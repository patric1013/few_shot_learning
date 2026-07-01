from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from .. import tracking
from ..artifacts import save_config, save_label_map, save_projector, save_prototypes
from ..config import CrossValidationConfig, coerce_cross_validation_config, cross_validation_config_to_flat_dict
from ..data import class_counts, scan_dataset
from ..embedding import extract_embeddings
from ..metrics import compute_prototypes, evaluate_train_test
from ..models import DinoEncoder, resolve_model_name
from ..transforms import build_eval_transform, build_train_transform
from ..utils import ensure_dir, select_device, set_seed, write_json
from ..viz import plot_confusion_matrix, plot_embeddings
from .classifier_config import _classifier_metadata
from .classifier_eval import _classifier_image_report, _classifier_report
from .classifier_training import _train_classifier_for_fold
from .encoder_state import _trainable_encoder_state
from .projector_training import _train_projector_for_fold
from .splits import _split_classifier_validation
from .stats import _mean_std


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
    tracking.log_run_outputs(out_dir, metrics, checkpoint_paths=[out_dir / "classifier.pt"])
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
        fold_run = tracking.start_run(f"fold_{fold_idx}", nested=True)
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
        tracking.log_run_outputs(fold_dir, fold_report, checkpoint_paths=[fold_dir / "classifier.pt"])
        tracking.end_run(fold_run)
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
    tracking.log_run_outputs(out_dir, summary)
    print("\n===== Train/Val 5-fold summary =====")
    print(
        "Classifier val accuracy: "
        f"{summary['classifier_val_accuracy']['mean']:.4f} +/- "
        f"{summary['classifier_val_accuracy']['std']:.4f}"
    )
    print(f"Saved train/val 5-fold artifacts to: {out_dir}")

def run_cross_validation(
    config_or_args: CrossValidationConfig | argparse.Namespace,
    *,
    run_name: str | None = None,
    nested: bool = False,
) -> None:
    args = coerce_cross_validation_config(config_or_args)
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
    parent_run = tracking.start_run(run_name or Path(args.out_dir).name, nested=nested)
    tracking.log_params(cross_validation_config_to_flat_dict(args))
    tracking.log_artifact(out_dir / "dataset_summary.json")

    if args.train_val_only:
        print(f"Using stratified train/val split on device: {device}")
        if args.train_val_folds is not None:
            run_train_val_kfold(args, out_dir, device, records, class_names)
            tracking.end_run(parent_run)
            return
        run_train_val(args, out_dir, device, records, class_names)
        tracking.end_run(parent_run)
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
        fold_run = tracking.start_run(f"fold_{fold_idx}", nested=True)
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
            tracking.log_run_outputs(fold_dir, fold_report, checkpoint_paths=[fold_dir / "classifier.pt"])
            tracking.end_run(fold_run)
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
        checkpoint_paths = [fold_dir / "projector.pt"]
        if classifier is not None:
            checkpoint_paths.append(fold_dir / "classifier.pt")
        tracking.log_run_outputs(fold_dir, fold_report, checkpoint_paths=checkpoint_paths)
        tracking.end_run(fold_run)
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
    tracking.log_run_outputs(out_dir, summary)
    tracking.end_run(parent_run)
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
