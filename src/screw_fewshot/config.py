from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path
    out_dir: Path


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "auto"
    num_workers: int = 0
    seed: int = 42


@dataclass(frozen=True)
class EncoderConfig:
    model: str = "dinov2_vits14"
    pooling: str = "cls"
    topk_patches: int = 8
    unfreeze_last_layers: int = 0


@dataclass(frozen=True)
class FoldConfig:
    folds: int = 5
    max_folds: int | None = None
    train_val_only: bool = False
    train_val_folds: int | None = None
    val_fraction: float = 0.2


@dataclass(frozen=True)
class AugmentationConfig:
    image_size: int = 224
    train_crop_scale_min: float = 0.92


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 80
    batch_size: int = 24
    samples_per_class: int = 4
    batches_per_epoch: int = 4
    lr: float = 1e-3
    backbone_lr: float = 1e-5
    weight_decay: float = 1e-4
    temperature: float = 0.07
    supcon_weight: float = 1.0
    ce_weight: float = 0.0
    eval_interval: int = 5
    patience: int = 20


@dataclass(frozen=True)
class ClassifierConfig:
    classifier_only: bool = False
    classifier_head: str = "linear"
    arcface_s: float = 30.0
    arcface_m: float = 0.2
    cosface_s: float = 30.0
    cosface_m: float = 0.2
    classifier_val_fraction: float = 0.0


@dataclass(frozen=True)
class ProjectionConfig:
    hidden_dim: int = 512
    embedding_dim: int = 256
    dropout: float = 0.1


@dataclass(frozen=True)
class CrossValidationConfig:
    paths: PathsConfig
    runtime: RuntimeConfig = RuntimeConfig()
    encoder: EncoderConfig = EncoderConfig()
    folding: FoldConfig = FoldConfig()
    augmentation: AugmentationConfig = AugmentationConfig()
    training: TrainingConfig = TrainingConfig()
    classifier: ClassifierConfig = ClassifierConfig()
    projection: ProjectionConfig = ProjectionConfig()

    @property
    def data_dir(self) -> Path:
        return self.paths.data_dir

    @property
    def out_dir(self) -> Path:
        return self.paths.out_dir

    @property
    def device(self) -> str:
        return self.runtime.device

    @property
    def num_workers(self) -> int:
        return self.runtime.num_workers

    @property
    def seed(self) -> int:
        return self.runtime.seed

    @property
    def model(self) -> str:
        return self.encoder.model

    @property
    def pooling(self) -> str:
        return self.encoder.pooling

    @property
    def topk_patches(self) -> int:
        return self.encoder.topk_patches

    @property
    def unfreeze_last_layers(self) -> int:
        return self.encoder.unfreeze_last_layers

    @property
    def folds(self) -> int:
        return self.folding.folds

    @property
    def max_folds(self) -> int | None:
        return self.folding.max_folds

    @property
    def train_val_only(self) -> bool:
        return self.folding.train_val_only

    @property
    def train_val_folds(self) -> int | None:
        return self.folding.train_val_folds

    @property
    def val_fraction(self) -> float:
        return self.folding.val_fraction

    @property
    def image_size(self) -> int:
        return self.augmentation.image_size

    @property
    def train_crop_scale_min(self) -> float:
        return self.augmentation.train_crop_scale_min

    @property
    def epochs(self) -> int:
        return self.training.epochs

    @property
    def batch_size(self) -> int:
        return self.training.batch_size

    @property
    def samples_per_class(self) -> int:
        return self.training.samples_per_class

    @property
    def batches_per_epoch(self) -> int:
        return self.training.batches_per_epoch

    @property
    def lr(self) -> float:
        return self.training.lr

    @property
    def backbone_lr(self) -> float:
        return self.training.backbone_lr

    @property
    def weight_decay(self) -> float:
        return self.training.weight_decay

    @property
    def temperature(self) -> float:
        return self.training.temperature

    @property
    def supcon_weight(self) -> float:
        return self.training.supcon_weight

    @property
    def ce_weight(self) -> float:
        return self.training.ce_weight

    @property
    def eval_interval(self) -> int:
        return self.training.eval_interval

    @property
    def patience(self) -> int:
        return self.training.patience

    @property
    def classifier_only(self) -> bool:
        return self.classifier.classifier_only

    @property
    def classifier_head(self) -> str:
        return self.classifier.classifier_head

    @property
    def arcface_s(self) -> float:
        return self.classifier.arcface_s

    @property
    def arcface_m(self) -> float:
        return self.classifier.arcface_m

    @property
    def cosface_s(self) -> float:
        return self.classifier.cosface_s

    @property
    def cosface_m(self) -> float:
        return self.classifier.cosface_m

    @property
    def classifier_val_fraction(self) -> float:
        return self.classifier.classifier_val_fraction

    @property
    def hidden_dim(self) -> int:
        return self.projection.hidden_dim

    @property
    def embedding_dim(self) -> int:
        return self.projection.embedding_dim

    @property
    def dropout(self) -> float:
        return self.projection.dropout


def cross_validation_config_from_namespace(args: argparse.Namespace) -> CrossValidationConfig:
    return CrossValidationConfig(
        paths=PathsConfig(data_dir=Path(args.data_dir), out_dir=Path(args.out_dir)),
        runtime=RuntimeConfig(device=args.device, num_workers=args.num_workers, seed=args.seed),
        encoder=EncoderConfig(
            model=args.model,
            pooling=args.pooling,
            topk_patches=args.topk_patches,
            unfreeze_last_layers=args.unfreeze_last_layers,
        ),
        folding=FoldConfig(
            folds=args.folds,
            max_folds=args.max_folds,
            train_val_only=args.train_val_only,
            train_val_folds=args.train_val_folds,
            val_fraction=args.val_fraction,
        ),
        augmentation=AugmentationConfig(
            image_size=args.image_size,
            train_crop_scale_min=args.train_crop_scale_min,
        ),
        training=TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            samples_per_class=args.samples_per_class,
            batches_per_epoch=args.batches_per_epoch,
            lr=args.lr,
            backbone_lr=args.backbone_lr,
            weight_decay=args.weight_decay,
            temperature=args.temperature,
            supcon_weight=args.supcon_weight,
            ce_weight=args.ce_weight,
            eval_interval=args.eval_interval,
            patience=args.patience,
        ),
        classifier=ClassifierConfig(
            classifier_only=args.classifier_only,
            classifier_head=args.classifier_head,
            arcface_s=args.arcface_s,
            arcface_m=args.arcface_m,
            cosface_s=args.cosface_s,
            cosface_m=args.cosface_m,
            classifier_val_fraction=args.classifier_val_fraction,
        ),
        projection=ProjectionConfig(
            hidden_dim=args.hidden_dim,
            embedding_dim=args.embedding_dim,
            dropout=args.dropout,
        ),
    )


def coerce_cross_validation_config(config_or_args: CrossValidationConfig | argparse.Namespace) -> CrossValidationConfig:
    if isinstance(config_or_args, CrossValidationConfig):
        return config_or_args
    if isinstance(config_or_args, argparse.Namespace):
        return cross_validation_config_from_namespace(config_or_args)
    raise TypeError(f"Unsupported cross-validation config type: {type(config_or_args)!r}")
