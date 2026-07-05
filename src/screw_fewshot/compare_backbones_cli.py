from __future__ import annotations

import argparse
from pathlib import Path

from .data import scan_dataset
from .embedding import extract_embeddings
from .metrics import evaluate_leave_one_out
from .models import DinoEncoder, resolve_model_name
from .transforms import build_eval_transform
from .utils import ensure_dir, select_device, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare raw DINOv2 backbone prototype baselines.")
    parser.add_argument("--data_dir", default="data/dataset")
    parser.add_argument("--models", nargs="+", default=["dinov2_vits14", "dinov2_vitb14"])
    parser.add_argument("--out_dir", default="artifacts/backbone_comparison")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = ensure_dir(args.out_dir)
    records, class_names = scan_dataset(args.data_dir)
    device = select_device(args.device)
    transform = build_eval_transform(args.image_size)
    reports = {}

    for model_name in args.models:
        encoder = DinoEncoder(model_name).to(device)
        embeddings, labels, _ = extract_embeddings(
            records,
            transform,
            encoder,
            device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            desc=f"compare {model_name}",
        )
        result = evaluate_leave_one_out(embeddings, labels, class_names)
        reports[model_name] = {
            "hf_model": resolve_model_name(model_name),
            **result.to_jsonable(),
        }
        print(f"{model_name}: leave-one-out accuracy={result.accuracy:.4f}")
        del encoder

    write_json(Path(out_dir) / "backbone_comparison.json", reports)
    print(f"Backbone comparison saved to: {out_dir}")


if __name__ == "__main__":
    main()
