from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from PIL import Image
from torch.utils.data import Dataset, Sampler

from .constants import IMAGE_EXTENSIONS


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: str
    label_idx: int


def scan_dataset(data_dir: str | Path) -> tuple[list[ImageRecord], list[str]]:
    data_root = Path(data_dir)
    if not data_root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_root}")

    class_dirs = sorted(p for p in data_root.iterdir() if p.is_dir())
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {data_root}")

    class_names = [p.name for p in class_dirs]
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    records: list[ImageRecord] = []
    for class_dir in class_dirs:
        image_paths = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise ValueError(f"No image files found in class directory: {class_dir}")
        for path in image_paths:
            records.append(
                ImageRecord(
                    path=path,
                    label=class_dir.name,
                    label_idx=label_to_idx[class_dir.name],
                )
            )

    return records, class_names


def class_counts(records: list[ImageRecord], class_names: list[str]) -> dict[str, int]:
    counts = {name: 0 for name in class_names}
    for record in records:
        counts[record.label] += 1
    return counts


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


class TwoCropDataset(Dataset):
    def __init__(self, records: list[ImageRecord], transform) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = load_rgb(record.path)
        return (
            self.transform(image),
            self.transform(image),
            record.label_idx,
            str(record.path),
        )


class ImageDataset(Dataset):
    def __init__(self, records: list[ImageRecord], transform) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = load_rgb(record.path)
        return self.transform(image), record.label_idx, str(record.path)


class BalancedBatchSampler(Sampler[list[int]]):
    """Sample P classes and K images per class, with replacement when needed."""

    def __init__(
        self,
        labels: list[int],
        classes_per_batch: int,
        samples_per_class: int,
        batches_per_epoch: int | None = None,
        seed: int = 42,
    ) -> None:
        if classes_per_batch < 2:
            raise ValueError("classes_per_batch must be at least 2")
        if samples_per_class < 2:
            raise ValueError("samples_per_class must be at least 2")

        self.labels = labels
        self.classes_per_batch = classes_per_batch
        self.samples_per_class = samples_per_class
        self.seed = seed
        self.epoch = 0
        self.by_class: dict[int, list[int]] = {}
        for idx, label in enumerate(labels):
            self.by_class.setdefault(label, []).append(idx)

        self.class_ids = sorted(self.by_class)
        self.classes_per_batch = min(classes_per_batch, len(self.class_ids))
        batch_size = self.classes_per_batch * self.samples_per_class
        self.batches_per_epoch = batches_per_epoch or max(1, math.ceil(len(labels) / batch_size))

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.batches_per_epoch):
            class_ids = rng.sample(self.class_ids, self.classes_per_batch)
            batch: list[int] = []
            for class_id in class_ids:
                indices = self.by_class[class_id]
                if len(indices) >= self.samples_per_class:
                    batch.extend(rng.sample(indices, self.samples_per_class))
                else:
                    batch.extend(rng.choice(indices) for _ in range(self.samples_per_class))
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.batches_per_epoch
