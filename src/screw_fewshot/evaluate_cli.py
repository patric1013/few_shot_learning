from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .artifacts import load_config, load_label_map, load_projector
from .data import scan_dataset
from .embedding import extract_embeddings
from .metrics import evaluate_leave_one_out
from .models import DinoEncoder
from .transforms import build_eval_transform
from .utils import ensure_dir, select_device, write_json
from .viz import plot_confusion_matrix, plot_embeddings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate raw DINOv2 and trained SupCon prototype embeddings.")
    parser.add_argument("--data_dir", default="data/dataset")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> None:
    artifacts_dir = Path(args.artifacts)
    output_dir = ensure_dir(artifacts_dir / "evaluation")
    config = load_config(artifacts_dir / "config.yaml")
    _, artifact_class_names = load_label_map(artifacts_dir)
    records, class_names = scan_dataset(args.data_dir)
    if class_names != artifact_class_names:
        raise ValueError("Dataset class names do not match artifact label_map.json")

    device = select_device(args.device)
    encoder = DinoEncoder(
        config["model"],
        pooling=config.get("pooling", "cls"),
        topk_patches=int(config.get("topk_patches", 8)),
    ).to(device)
    projector, _ = load_projector(artifacts_dir / "projector.pt", device)
    transform = build_eval_transform(int(config.get("image_size", 224)))

    raw_embeddings, labels, _ = extract_embeddings(
        records,
        transform,
        encoder,
        device,
        projector=None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        desc="raw eval",
    )
    raw_result = evaluate_leave_one_out(raw_embeddings, labels, class_names)

    projected_embeddings, _, _ = extract_embeddings(
        records,
        transform,
        encoder,
        device,
        projector=projector,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        desc="projected eval",
    )
    projected_result = evaluate_leave_one_out(projected_embeddings, labels, class_names)

    report = {
        "baseline_raw": raw_result.to_jsonable(),
        "projected_supcon": projected_result.to_jsonable(),
        "projector_trained_on_all_images": True,
    }
    write_json(output_dir / "evaluation_metrics.json", report)
    plot_confusion_matrix(raw_result.confusion_matrix, class_names, output_dir / "baseline_raw_confusion_matrix.png")
    plot_confusion_matrix(projected_result.confusion_matrix, class_names, output_dir / "projected_confusion_matrix.png")
    plot_embeddings(raw_embeddings, labels, class_names, output_dir / "embeddings_raw.png", "Raw DINOv2 Embeddings", args.seed)
    plot_embeddings(projected_embeddings, labels, class_names, output_dir / "embeddings_projected.png", "SupCon Projected Embeddings", args.seed)
    print(f"Raw DINOv2 leave-one-out accuracy: {raw_result.accuracy:.4f}")
    print(f"SupCon projected leave-one-out accuracy: {projected_result.accuracy:.4f}")
    print(f"Evaluation report saved to: {output_dir}")


def main() -> None:
    parser = build_parser()
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
