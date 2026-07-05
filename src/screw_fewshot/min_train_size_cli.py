from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .data import BalancedBatchSampler, ImageRecord, class_counts, load_rgb, scan_dataset
from .losses import SupConLoss
from .metrics import evaluate_train_test, l2_normalize
from .models import DinoEncoder, ProjectorConfig, build_projector, resolve_model_name
from .transforms import build_eval_transform, build_train_transform
from .utils import ensure_dir, select_device, set_seed, write_json


class RepeatedImageDataset(Dataset):
    def __init__(self, records: list[ImageRecord], transform, views_per_image: int) -> None:
        self.records = records
        self.transform = transform
        self.views_per_image = views_per_image

    def __len__(self) -> int:
        return len(self.records) * self.views_per_image

    def __getitem__(self, index: int):
        record = self.records[index // self.views_per_image]
        image: Image.Image = load_rgb(record.path)
        return self.transform(image), record.label_idx, str(record.path), index // self.views_per_image


@dataclass(frozen=True)
class SplitData:
    train_indices: list[int]
    val_indices: list[int]
    train_records: list[ImageRecord]
    val_records: list[ImageRecord]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep per-class training set size with the remaining images used as validation."
    )
    parser.add_argument("--data_dir", default="data/dataset")
    parser.add_argument("--model", default="dinov2_vits14")
    parser.add_argument("--out_dir", default="artifacts_min_train_size")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--min_shots", type=int, default=1)
    parser.add_argument("--max_shots", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--target_accuracy", type=float, default=1.0)
    parser.add_argument("--stop_after_target", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--augmented_views_per_image", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--samples_per_class", type=int, default=4)
    parser.add_argument("--batches_per_epoch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=0)
    return parser


def _mean_std(values: list[float]) -> dict[str, float]:
    array = np.array(values, dtype=np.float64)
    return {"mean": float(array.mean()), "std": float(array.std(ddof=0))}


@torch.no_grad()
def _extract_features(
    records: list[ImageRecord],
    transform,
    encoder: DinoEncoder,
    device: torch.device,
    *,
    views_per_image: int,
    batch_size: int,
    num_workers: int,
    desc: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    dataset = RepeatedImageDataset(records, transform, views_per_image)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    encoder.eval()
    features = []
    labels = []
    paths = []
    for images, batch_labels, batch_paths, _ in tqdm(loader, desc=desc):
        encoded = encoder(images.to(device))
        features.append(encoded.detach().cpu().numpy())
        labels.append(batch_labels.numpy())
        paths.extend(batch_paths)
    return np.concatenate(features, axis=0), np.concatenate(labels, axis=0), paths


def _make_split(records: list[ImageRecord], shots_per_class: int, seed: int) -> SplitData:
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = {}
    for idx, record in enumerate(records):
        by_class.setdefault(record.label_idx, []).append(idx)

    train_indices: list[int] = []
    val_indices: list[int] = []
    for label_idx in sorted(by_class):
        class_indices = np.array(by_class[label_idx], dtype=np.int64)
        rng.shuffle(class_indices)
        selected = class_indices[:shots_per_class].tolist()
        held_out = class_indices[shots_per_class:].tolist()
        train_indices.extend(selected)
        val_indices.extend(held_out)

    train_indices.sort()
    val_indices.sort()
    return SplitData(
        train_indices=train_indices,
        val_indices=val_indices,
        train_records=[records[idx] for idx in train_indices],
        val_records=[records[idx] for idx in val_indices],
    )


def _project_features(
    projector: torch.nn.Module,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    projector.eval()
    projected = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start : start + batch_size]).float().to(device)
            projected.append(projector(batch).detach().cpu().numpy())
    return l2_normalize(np.concatenate(projected, axis=0))


def _train_projector_on_cached_features(
    *,
    train_records: list[ImageRecord],
    augmented_features: np.ndarray,
    eval_features: np.ndarray,
    train_indices: list[int],
    class_names: list[str],
    device: torch.device,
    args: argparse.Namespace,
    seed: int,
) -> tuple[torch.nn.Module, ProjectorConfig, dict]:
    set_seed(seed)
    labels_list = [record.label_idx for record in train_records]
    labels_tensor = torch.tensor(labels_list, dtype=torch.long, device=device)
    samples_per_class = min(args.samples_per_class, max(2, len(train_records)))
    classes_per_batch = min(len(class_names), max(2, args.batch_size // samples_per_class))
    sampler = BalancedBatchSampler(
        labels_list,
        classes_per_batch=classes_per_batch,
        samples_per_class=samples_per_class,
        batches_per_epoch=args.batches_per_epoch,
        seed=seed,
    )

    projector_config = ProjectorConfig(
        input_dim=eval_features.shape[1],
        hidden_dim=args.hidden_dim,
        output_dim=args.embedding_dim,
        dropout=args.dropout,
    )
    projector = build_projector(projector_config).to(device)
    criterion = SupConLoss(temperature=args.temperature)
    optimizer = torch.optim.AdamW(projector.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(seed)

    train_feature_views = augmented_features[np.array(train_indices)]
    train_eval_features = eval_features[np.array(train_indices)]
    train_labels_np = np.array(labels_list, dtype=np.int64)

    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        projector.train()
        losses = []
        for batch_indices in sampler:
            view_a = []
            view_b = []
            for idx in batch_indices:
                choices = rng.choice(args.augmented_views_per_image, size=2, replace=True)
                view_a.append(train_feature_views[idx, choices[0]])
                view_b.append(train_feature_views[idx, choices[1]])
            batch_labels = labels_tensor[torch.tensor(batch_indices, dtype=torch.long, device=device)]
            features_a = torch.tensor(np.stack(view_a), dtype=torch.float32, device=device)
            features_b = torch.tensor(np.stack(view_b), dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            projected = projector(torch.cat([features_a, features_b], dim=0))
            projected = torch.stack(projected.chunk(2, dim=0), dim=1)
            loss = criterion(projected, batch_labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        mean_loss = float(np.mean(losses)) if losses else 0.0
        row = {"epoch": epoch, "loss": mean_loss}
        should_eval = epoch == 1 or epoch % args.eval_interval == 0 or epoch == args.epochs
        if should_eval:
            train_projected = _project_features(projector, train_eval_features, device, args.batch_size)
            train_result = evaluate_train_test(
                train_projected,
                train_labels_np,
                train_projected,
                train_labels_np,
                class_names,
            )
            margin = train_result.distances["margin_nearest_between_minus_within"]
            score = train_result.accuracy + 0.01 * margin
            row.update({"train_accuracy": train_result.accuracy, "margin": margin, "score": score})
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in projector.state_dict().items()}
        history.append(row)

        if best_state is not None and epoch - best_epoch >= args.patience:
            break

    if best_state is not None:
        projector.load_state_dict(best_state)

    return projector, projector_config, {"best_epoch": best_epoch, "history": history}


def run_min_train_size(args: argparse.Namespace) -> None:
    start = time.time()
    out_dir = ensure_dir(args.out_dir)
    device = select_device(args.device)
    records, class_names = scan_dataset(args.data_dir)
    counts = class_counts(records, class_names)
    min_count = min(counts.values())
    max_shots = args.max_shots if args.max_shots is not None else min_count - 1
    if args.min_shots < 1:
        raise ValueError("min_shots must be at least 1")
    if max_shots >= min_count:
        raise ValueError("max_shots must leave at least one validation image per class")
    if args.augmented_views_per_image < 2:
        raise ValueError("augmented_views_per_image must be at least 2")

    write_json(out_dir / "dataset_summary.json", {"num_images": len(records), "class_counts": counts})
    print(f"Loaded {len(records)} images from {len(class_names)} classes")
    print(f"Class counts: {counts}")
    print(f"Sweeping {args.min_shots}..{max_shots} shots/class on device: {device}")

    set_seed(args.seeds[0])
    encoder = DinoEncoder(args.model).to(device)
    eval_transform = build_eval_transform(args.image_size)
    train_transform = build_train_transform(args.image_size)
    eval_features, labels, paths = _extract_features(
        records,
        eval_transform,
        encoder,
        device,
        views_per_image=1,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        desc="eval DINOv2 features",
    )

    augmented_by_seed = {}
    for seed in args.seeds:
        set_seed(seed)
        augmented_flat, _, _ = _extract_features(
            records,
            train_transform,
            encoder,
            device,
            views_per_image=args.augmented_views_per_image,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            desc=f"augmented DINOv2 features seed {seed}",
        )
        augmented_by_seed[seed] = augmented_flat.reshape(
            len(records),
            args.augmented_views_per_image,
            eval_features.shape[1],
        )

    shot_reports = []
    first_matching_shots = None
    for shots_per_class in range(args.min_shots, max_shots + 1):
        print(f"\n===== {shots_per_class} shots/class =====")
        seed_reports = []
        raw_accuracies = []
        projected_accuracies = []

        for seed in args.seeds:
            split = _make_split(records, shots_per_class, seed)
            train_idx = np.array(split.train_indices, dtype=np.int64)
            val_idx = np.array(split.val_indices, dtype=np.int64)
            train_labels = labels[train_idx]
            val_labels = labels[val_idx]

            raw_result = evaluate_train_test(
                l2_normalize(eval_features[train_idx]),
                train_labels,
                l2_normalize(eval_features[val_idx]),
                val_labels,
                class_names,
            )

            projector, _, train_info = _train_projector_on_cached_features(
                train_records=split.train_records,
                augmented_features=augmented_by_seed[seed],
                eval_features=eval_features,
                train_indices=split.train_indices,
                class_names=class_names,
                device=device,
                args=args,
                seed=seed + shots_per_class * 1000,
            )
            projected_all = _project_features(projector, eval_features, device, args.batch_size)
            projected_result = evaluate_train_test(
                projected_all[train_idx],
                train_labels,
                projected_all[val_idx],
                val_labels,
                class_names,
            )

            raw_accuracies.append(raw_result.accuracy)
            projected_accuracies.append(projected_result.accuracy)
            seed_report = {
                "seed": seed,
                "train_size": len(split.train_records),
                "val_size": len(split.val_records),
                "raw_val_accuracy": raw_result.accuracy,
                "projected_val_accuracy": projected_result.accuracy,
                "best_epoch": train_info["best_epoch"],
                "train_paths": [paths[idx] for idx in split.train_indices],
                "val_paths": [paths[idx] for idx in split.val_indices],
            }
            seed_reports.append(seed_report)
            print(
                f"seed={seed} train={len(split.train_records)} val={len(split.val_records)} "
                f"raw={raw_result.accuracy:.4f} projected={projected_result.accuracy:.4f}"
            )

        shot_report = {
            "shots_per_class": shots_per_class,
            "train_size": shots_per_class * len(class_names),
            "val_size": len(records) - shots_per_class * len(class_names),
            "raw_val_accuracy": _mean_std(raw_accuracies),
            "projected_val_accuracy": _mean_std(projected_accuracies),
            "projected_val_accuracy_min": float(min(projected_accuracies)),
            "seeds": seed_reports,
        }
        shot_reports.append(shot_report)
        write_json(out_dir / "min_train_size_summary.json", {"shots": shot_reports})

        if min(projected_accuracies) >= args.target_accuracy and first_matching_shots is None:
            first_matching_shots = shots_per_class
            if args.stop_after_target:
                break

    summary = {
        "data_dir": str(Path(args.data_dir).resolve()),
        "model": args.model,
        "hf_model": resolve_model_name(args.model),
        "seed_values": args.seeds,
        "target_accuracy": args.target_accuracy,
        "first_matching_shots_per_class": first_matching_shots,
        "first_matching_total_train_images": (
            first_matching_shots * len(class_names) if first_matching_shots is not None else None
        ),
        "class_counts": counts,
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "samples_per_class": args.samples_per_class,
            "batches_per_epoch": args.batches_per_epoch,
            "augmented_views_per_image": args.augmented_views_per_image,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "temperature": args.temperature,
            "patience": args.patience,
        },
        "notes": (
            "The frozen DINOv2 encoder is evaluated once per split image, and stochastic training "
            "augmentations are cached as DINOv2 features before SupCon projector training. "
            "Validation images are never used for projector training or prototype construction."
        ),
        "shots": shot_reports,
        "runtime_seconds": time.time() - start,
    }
    write_json(out_dir / "min_train_size_summary.json", summary)

    if first_matching_shots is None:
        print("\nNo tested shot count reached the target accuracy for every seed.")
    else:
        total = first_matching_shots * len(class_names)
        print(f"\nFirst matching size: {first_matching_shots} shots/class ({total} total training images)")
    print(f"Saved summary to: {out_dir / 'min_train_size_summary.json'}")


def main() -> None:
    parser = build_parser()
    run_min_train_size(parser.parse_args())


if __name__ == "__main__":
    main()
