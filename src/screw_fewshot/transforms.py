from __future__ import annotations

from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .constants import DINO_MEAN, DINO_STD


def build_train_transform(image_size: int = 224, crop_scale_min: float = 0.92):
    if not 0.0 < crop_scale_min <= 1.0:
        raise ValueError("crop_scale_min must be in (0, 1]")

    return transforms.Compose(
        [
            transforms.Resize(image_size + 32, interpolation=InterpolationMode.BICUBIC),
            transforms.RandomResizedCrop(
                image_size,
                scale=(crop_scale_min, 1.0),
                ratio=(1.0, 1.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomApply(
                [
                    transforms.RandomRotation(
                        degrees=(-180, 180),
                        interpolation=InterpolationMode.BILINEAR,
                        fill=(128, 128, 128),
                    )
                ],
                p=0.7,
            ),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.15, contrast=0.15)],
                p=0.5,
            ),
            transforms.ToTensor(),
            transforms.Normalize(DINO_MEAN, DINO_STD),
        ]
    )


def build_eval_transform(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(DINO_MEAN, DINO_STD),
        ]
    )
