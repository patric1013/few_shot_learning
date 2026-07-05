from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data import ImageDataset
from ..metrics import confusion_matrix, per_class_report
from ..models import DinoEncoder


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
    total_loss = 0.0
    total_samples = 0
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for start in range(0, len(embeddings), batch_size):
            batch = torch.from_numpy(embeddings[start : start + batch_size]).float().to(device)
            batch_labels = torch.from_numpy(labels[start : start + batch_size]).long().to(device)
            logits = classifier(batch)
            total_loss += float(criterion(logits, batch_labels).detach().cpu().item())
            total_samples += int(batch_labels.shape[0])
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    predicted_labels = np.concatenate(predictions, axis=0) if predictions else np.array([], dtype=np.int64)
    matrix = confusion_matrix(labels, predicted_labels, len(class_names))
    return {
        "accuracy": float(np.mean(predicted_labels == labels)),
        "loss": total_loss / total_samples if total_samples else 0.0,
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
    total_loss = 0.0
    total_samples = 0
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for images, labels, _ in tqdm(loader, desc=desc):
            images = images.to(device)
            labels_device = labels.to(device)
            logits = classifier(encoder(images))
            total_loss += float(criterion(logits, labels_device).detach().cpu().item())
            total_samples += int(labels_device.shape[0])
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            labels_all.append(labels.numpy())
    predicted_labels = np.concatenate(predictions, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    matrix = confusion_matrix(labels, predicted_labels, len(class_names))
    return {
        "accuracy": float(np.mean(predicted_labels == labels)),
        "loss": total_loss / total_samples if total_samples else 0.0,
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class_report(matrix, class_names),
    }
