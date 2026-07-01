from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .models import ProjectorConfig, build_projector, projector_from_checkpoint
from .utils import read_json, read_yaml, write_json, write_yaml


def save_label_map(out_dir: str | Path, class_names: list[str]) -> None:
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    idx_to_label = {str(idx): name for idx, name in enumerate(class_names)}
    write_json(Path(out_dir) / "label_map.json", {"label_to_idx": label_to_idx, "idx_to_label": idx_to_label})


def load_label_map(artifacts_dir: str | Path) -> tuple[dict[str, int], list[str]]:
    data = read_json(Path(artifacts_dir) / "label_map.json")
    label_to_idx = {str(k): int(v) for k, v in data["label_to_idx"].items()}
    idx_to_label_data = data["idx_to_label"]
    class_names = [idx_to_label_data[str(idx)] for idx in range(len(idx_to_label_data))]
    return label_to_idx, class_names


def save_projector(
    path: str | Path,
    projector,
    config: ProjectorConfig,
    model_name: str,
) -> None:
    torch.save(
        {
            "state_dict": projector.state_dict(),
            "input_dim": config.input_dim,
            "hidden_dim": config.hidden_dim,
            "output_dim": config.output_dim,
            "dropout": config.dropout,
            "model_name": model_name,
        },
        path,
    )


def load_projector(path: str | Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device)
    projector = projector_from_checkpoint(checkpoint).to(device)
    projector.eval()
    return projector, checkpoint


def save_prototypes(path: str | Path, prototypes: np.ndarray) -> None:
    np.save(path, prototypes)


def load_prototypes(path: str | Path) -> np.ndarray:
    return np.load(path)


def save_config(path: str | Path, config: dict) -> None:
    write_yaml(path, config)


def load_config(path: str | Path) -> dict:
    return read_yaml(path)
