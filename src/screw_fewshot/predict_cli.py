from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .artifacts import load_config, load_label_map, load_projector, load_prototypes
from .embedding import embed_single_image
from .metrics import l2_normalize
from .models import DinoEncoder
from .transforms import build_eval_transform
from .utils import select_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict screw model from a trained prototype artifact directory.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--topk", type=int, default=3)
    return parser


def predict(args: argparse.Namespace) -> dict:
    artifacts_dir = Path(args.artifacts)
    config = load_config(artifacts_dir / "config.yaml")
    _, class_names = load_label_map(artifacts_dir)
    device = select_device(args.device)

    encoder = DinoEncoder(
        config["model"],
        pooling=config.get("pooling", "cls"),
        topk_patches=int(config.get("topk_patches", 8)),
    ).to(device)
    projector, _ = load_projector(artifacts_dir / "projector.pt", device)
    prototypes = l2_normalize(load_prototypes(artifacts_dir / "prototypes.npy"))
    transform = build_eval_transform(int(config.get("image_size", 224)))

    embedding = embed_single_image(args.image, transform, encoder, device, projector=projector)
    scores = prototypes @ embedding
    order = np.argsort(scores)[::-1][: max(1, args.topk)]
    topk = [(class_names[int(idx)], float(scores[int(idx)])) for idx in order]
    return {"label": topk[0][0], "score": topk[0][1], "topk": topk}


def main() -> None:
    parser = build_parser()
    result = predict(parser.parse_args())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
