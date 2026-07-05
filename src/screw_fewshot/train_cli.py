from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .artifacts import save_config, save_label_map, save_projector, save_prototypes
from .data import BalancedBatchSampler, TwoCropDataset, class_counts, scan_dataset
from .embedding import extract_embeddings
from .losses import SupConLoss
from .metrics import compute_prototypes, evaluate_leave_one_out
from .models import DinoEncoder, ProjectorConfig, build_projector, resolve_model_name
from .transforms import build_eval_transform, build_train_transform
from .utils import ensure_dir, select_device, set_seed, write_json
from .viz import plot_confusion_matrix, plot_embeddings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train DINOv2 + SupCon prototype screw recognizer.")
    parser.add_argument("--data_dir", default="data/dataset")
    parser.add_argument("--model", default="dinov2_vits14")
    parser.add_argument("--pooling", default="cls", choices=["cls", "mean", "cls_mean", "cls_topk_attn"])
    parser.add_argument("--topk_patches", type=int, default=8)
    parser.add_argument("--out_dir", default="artifacts")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--train_crop_scale_min", type=float, default=0.92)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--samples_per_class", type=int, default=4)
    parser.add_argument("--batches_per_epoch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval_interval", type=int, default=10)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def train(args: argparse.Namespace) -> None:
    start_time = time.time()
    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    device = select_device(args.device)

    records, class_names = scan_dataset(args.data_dir)
    counts = class_counts(records, class_names)
    if len(class_names) < 2:
        raise ValueError("At least two screw classes are required for contrastive training")
    if min(counts.values()) < 2:
        raise ValueError("Each class needs at least two images for leave-one-out prototype evaluation")

    save_label_map(out_dir, class_names)
    write_json(out_dir / "dataset_summary.json", {"num_images": len(records), "class_counts": counts})

    print(f"Loaded {len(records)} images from {len(class_names)} classes")
    print(f"Class counts: {counts}")
    print(f"Using device: {device}")

    encoder = DinoEncoder(args.model, pooling=args.pooling, topk_patches=args.topk_patches).to(device)
    eval_transform = build_eval_transform(args.image_size)
    train_transform = build_train_transform(args.image_size, crop_scale_min=args.train_crop_scale_min)

    raw_embeddings, labels, image_paths = extract_embeddings(
        records,
        eval_transform,
        encoder,
        device,
        projector=None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        desc="raw DINOv2",
    )
    raw_result = evaluate_leave_one_out(raw_embeddings, labels, class_names)
    raw_report = raw_result.to_jsonable()
    raw_report["model"] = args.model
    raw_report["hf_model"] = resolve_model_name(args.model)
    raw_report["image_paths"] = image_paths
    write_json(out_dir / "baseline_raw_metrics.json", raw_report)
    plot_confusion_matrix(raw_result.confusion_matrix, class_names, out_dir / "baseline_raw_confusion_matrix.png")
    plot_embeddings(raw_embeddings, labels, class_names, out_dir / "embeddings_raw.png", "Raw DINOv2 Embeddings", args.seed)
    print(f"Raw DINOv2 leave-one-out accuracy: {raw_result.accuracy:.4f}")

    projector_config = ProjectorConfig(
        input_dim=encoder.output_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.embedding_dim,
        dropout=args.dropout,
    )
    projector = build_projector(projector_config).to(device)
    criterion = SupConLoss(temperature=args.temperature)
    optimizer = torch.optim.AdamW(projector.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    labels_list = [record.label_idx for record in records]
    classes_per_batch = min(len(class_names), max(2, args.batch_size // args.samples_per_class))
    sampler = BalancedBatchSampler(
        labels_list,
        classes_per_batch=classes_per_batch,
        samples_per_class=args.samples_per_class,
        batches_per_epoch=args.batches_per_epoch,
        seed=args.seed,
    )
    train_dataset = TwoCropDataset(records, train_transform)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        projector.train()
        losses = []
        for view_a, view_b, batch_labels, _ in tqdm(train_loader, desc=f"epoch {epoch:03d}", leave=False):
            batch_labels = batch_labels.to(device)
            images = torch.cat([view_a, view_b], dim=0).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                features = encoder(images)
            projected = projector(features)
            projected = torch.stack(projected.chunk(2, dim=0), dim=1)
            loss = criterion(projected, batch_labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        mean_loss = float(np.mean(losses)) if losses else 0.0
        should_eval = epoch == 1 or epoch % args.eval_interval == 0 or epoch == args.epochs
        row = {"epoch": epoch, "loss": mean_loss}

        if should_eval:
            projected_embeddings, _, _ = extract_embeddings(
                records,
                eval_transform,
                encoder,
                device,
                projector=projector,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                desc=f"eval epoch {epoch:03d}",
            )
            result = evaluate_leave_one_out(projected_embeddings, labels, class_names)
            margin = result.distances["margin_nearest_between_minus_within"]
            score = result.accuracy + 0.01 * margin
            row.update({"loo_accuracy": result.accuracy, "margin": margin, "score": score})
            print(
                f"Epoch {epoch:03d} loss={mean_loss:.4f} "
                f"loo_acc={result.accuracy:.4f} margin={margin:.4f}"
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()}
        else:
            print(f"Epoch {epoch:03d} loss={mean_loss:.4f}")

        history.append(row)
        if best_state is not None and epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}")
            break

    if best_state is not None:
        projector.load_state_dict(best_state)

    final_embeddings, _, _ = extract_embeddings(
        records,
        eval_transform,
        encoder,
        device,
        projector=projector,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        desc="final projected",
    )
    final_result = evaluate_leave_one_out(final_embeddings, labels, class_names)
    prototypes, prototype_class_ids = compute_prototypes(final_embeddings, labels)
    if not np.array_equal(prototype_class_ids, np.arange(len(class_names))):
        raise RuntimeError("Prototype class order does not match label map")

    save_projector(out_dir / "projector.pt", projector, projector_config, args.model)
    save_prototypes(out_dir / "prototypes.npy", prototypes)
    np.save(out_dir / "train_embeddings.npy", final_embeddings)
    np.save(out_dir / "train_labels.npy", labels)

    metrics = {
        "model": args.model,
        "hf_model": resolve_model_name(args.model),
        "best_epoch": best_epoch,
        "projector_trained_on_all_images": True,
        "baseline_raw": raw_result.to_jsonable(),
        "projected_supcon": final_result.to_jsonable(),
        "history": history,
        "runtime_seconds": time.time() - start_time,
    }
    write_json(out_dir / "metrics.json", metrics)
    write_json(out_dir / "training_history.json", history)
    plot_confusion_matrix(final_result.confusion_matrix, class_names, out_dir / "confusion_matrix.png")
    plot_embeddings(final_embeddings, labels, class_names, out_dir / "embeddings_projected.png", "SupCon Projected Embeddings", args.seed)
    save_config(
        out_dir / "config.yaml",
        {
            "data_dir": str(Path(args.data_dir).resolve()),
            "model": args.model,
            "hf_model": resolve_model_name(args.model),
            "pooling": args.pooling,
            "topk_patches": args.topk_patches,
            "image_size": args.image_size,
            "closed_set": True,
            "encoder_frozen": True,
            "projector": {
                "input_dim": projector_config.input_dim,
                "hidden_dim": projector_config.hidden_dim,
                "output_dim": projector_config.output_dim,
                "dropout": projector_config.dropout,
            },
            "augmentation": {
                "rotation_degrees": [-180, 180],
                "rotation_probability": 0.7,
                "brightness": 0.15,
                "contrast": 0.15,
                "color_probability": 0.5,
                "random_resized_crop_scale": [args.train_crop_scale_min, 1.0],
            },
            "training": {
                "epochs_requested": args.epochs,
                "best_epoch": best_epoch,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "temperature": args.temperature,
                "seed": args.seed,
            },
        },
    )

    print(f"Final SupCon leave-one-out accuracy: {final_result.accuracy:.4f}")
    print(f"Artifacts saved to: {out_dir}")


def main() -> None:
    parser = build_parser()
    train(parser.parse_args())


if __name__ == "__main__":
    main()
