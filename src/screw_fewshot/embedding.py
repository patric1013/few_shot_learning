from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import ImageDataset, ImageRecord, load_rgb
from .metrics import l2_normalize


@torch.no_grad()
def extract_embeddings(
    records: list[ImageRecord],
    transform,
    encoder,
    device: torch.device,
    projector=None,
    batch_size: int = 32,
    num_workers: int = 0,
    desc: str = "extract",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    dataset = ImageDataset(records, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    encoder.eval()
    if projector is not None:
        projector.eval()

    all_embeddings = []
    all_labels = []
    all_paths = []
    for images, labels, paths in tqdm(loader, desc=desc):
        images = images.to(device)
        features = encoder(images)
        if projector is not None:
            features = projector(features)
        all_embeddings.append(features.detach().cpu().numpy())
        all_labels.append(labels.numpy())
        all_paths.extend(paths)

    embeddings = np.concatenate(all_embeddings, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    return l2_normalize(embeddings), labels_np, all_paths


@torch.no_grad()
def embed_single_image(
    image_path: str | Path,
    transform,
    encoder,
    device: torch.device,
    projector=None,
) -> np.ndarray:
    image: Image.Image = load_rgb(image_path)
    tensor = transform(image).unsqueeze(0).to(device)
    encoder.eval()
    if projector is not None:
        projector.eval()
    features = encoder(tensor)
    if projector is not None:
        features = projector(features)
    return l2_normalize(features.detach().cpu().numpy())[0]
