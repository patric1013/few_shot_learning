from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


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
    cosine_s: float = 30.0
    mlp_hidden_dim: int = 512
    mlp_dropout: float = 0.1
    subcenter_k: int = 3
    subcenter_s: float = 30.0
    subcenter_m: float = 0.2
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
    def cosine_s(self) -> float:
        return self.classifier.cosine_s

    @property
    def mlp_hidden_dim(self) -> int:
        return self.classifier.mlp_hidden_dim

    @property
    def mlp_dropout(self) -> float:
        return self.classifier.mlp_dropout

    @property
    def subcenter_k(self) -> int:
        return self.classifier.subcenter_k

    @property
    def subcenter_s(self) -> float:
        return self.classifier.subcenter_s

    @property
    def subcenter_m(self) -> float:
        return self.classifier.subcenter_m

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


_CONFIG_KEYS = {
    "data_dir",
    "out_dir",
    "device",
    "num_workers",
    "seed",
    "model",
    "pooling",
    "topk_patches",
    "unfreeze_last_layers",
    "folds",
    "max_folds",
    "train_val_only",
    "train_val_folds",
    "val_fraction",
    "image_size",
    "train_crop_scale_min",
    "epochs",
    "batch_size",
    "samples_per_class",
    "batches_per_epoch",
    "lr",
    "backbone_lr",
    "weight_decay",
    "temperature",
    "supcon_weight",
    "ce_weight",
    "eval_interval",
    "patience",
    "classifier_only",
    "classifier_head",
    "arcface_s",
    "arcface_m",
    "cosface_s",
    "cosface_m",
    "cosine_s",
    "mlp_hidden_dim",
    "mlp_dropout",
    "subcenter_k",
    "subcenter_s",
    "subcenter_m",
    "classifier_val_fraction",
    "hidden_dim",
    "embedding_dim",
    "dropout",
}


def default_cross_validation_config() -> CrossValidationConfig:
    return CrossValidationConfig(paths=PathsConfig(data_dir=Path("data/dataset"), out_dir=Path("artifacts_5fold")))


def cross_validation_config_to_flat_dict(config: CrossValidationConfig) -> dict[str, Any]:
    return {
        "data_dir": config.data_dir,
        "out_dir": config.out_dir,
        "device": config.device,
        "num_workers": config.num_workers,
        "seed": config.seed,
        "model": config.model,
        "pooling": config.pooling,
        "topk_patches": config.topk_patches,
        "unfreeze_last_layers": config.unfreeze_last_layers,
        "folds": config.folds,
        "max_folds": config.max_folds,
        "train_val_only": config.train_val_only,
        "train_val_folds": config.train_val_folds,
        "val_fraction": config.val_fraction,
        "image_size": config.image_size,
        "train_crop_scale_min": config.train_crop_scale_min,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "samples_per_class": config.samples_per_class,
        "batches_per_epoch": config.batches_per_epoch,
        "lr": config.lr,
        "backbone_lr": config.backbone_lr,
        "weight_decay": config.weight_decay,
        "temperature": config.temperature,
        "supcon_weight": config.supcon_weight,
        "ce_weight": config.ce_weight,
        "eval_interval": config.eval_interval,
        "patience": config.patience,
        "classifier_only": config.classifier_only,
        "classifier_head": config.classifier_head,
        "arcface_s": config.arcface_s,
        "arcface_m": config.arcface_m,
        "cosface_s": config.cosface_s,
        "cosface_m": config.cosface_m,
        "cosine_s": config.cosine_s,
        "mlp_hidden_dim": config.mlp_hidden_dim,
        "mlp_dropout": config.mlp_dropout,
        "subcenter_k": config.subcenter_k,
        "subcenter_s": config.subcenter_s,
        "subcenter_m": config.subcenter_m,
        "classifier_val_fraction": config.classifier_val_fraction,
        "hidden_dim": config.hidden_dim,
        "embedding_dim": config.embedding_dim,
        "dropout": config.dropout,
    }


def _config_from_flat_dict(values: Mapping[str, Any]) -> CrossValidationConfig:
    return CrossValidationConfig(
        paths=PathsConfig(data_dir=Path(values["data_dir"]), out_dir=Path(values["out_dir"])),
        runtime=RuntimeConfig(
            device=values["device"],
            num_workers=values["num_workers"],
            seed=values["seed"],
        ),
        encoder=EncoderConfig(
            model=values["model"],
            pooling=values["pooling"],
            topk_patches=values["topk_patches"],
            unfreeze_last_layers=values["unfreeze_last_layers"],
        ),
        folding=FoldConfig(
            folds=values["folds"],
            max_folds=values["max_folds"],
            train_val_only=values["train_val_only"],
            train_val_folds=values["train_val_folds"],
            val_fraction=values["val_fraction"],
        ),
        augmentation=AugmentationConfig(
            image_size=values["image_size"],
            train_crop_scale_min=values["train_crop_scale_min"],
        ),
        training=TrainingConfig(
            epochs=values["epochs"],
            batch_size=values["batch_size"],
            samples_per_class=values["samples_per_class"],
            batches_per_epoch=values["batches_per_epoch"],
            lr=values["lr"],
            backbone_lr=values["backbone_lr"],
            weight_decay=values["weight_decay"],
            temperature=values["temperature"],
            supcon_weight=values["supcon_weight"],
            ce_weight=values["ce_weight"],
            eval_interval=values["eval_interval"],
            patience=values["patience"],
        ),
        classifier=ClassifierConfig(
            classifier_only=values["classifier_only"],
            classifier_head=values["classifier_head"],
            arcface_s=values["arcface_s"],
            arcface_m=values["arcface_m"],
            cosface_s=values["cosface_s"],
            cosface_m=values["cosface_m"],
            cosine_s=values["cosine_s"],
            mlp_hidden_dim=values["mlp_hidden_dim"],
            mlp_dropout=values["mlp_dropout"],
            subcenter_k=values["subcenter_k"],
            subcenter_s=values["subcenter_s"],
            subcenter_m=values["subcenter_m"],
            classifier_val_fraction=values["classifier_val_fraction"],
        ),
        projection=ProjectionConfig(
            hidden_dim=values["hidden_dim"],
            embedding_dim=values["embedding_dim"],
            dropout=values["dropout"],
        ),
    )


def _namespace_to_flat_dict(args: argparse.Namespace) -> dict[str, Any]:
    return {key: getattr(args, key) for key in _CONFIG_KEYS if hasattr(args, key)}


def _section(mapping: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = mapping.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected YAML section '{key}' to be a mapping")
    return value


def _copy_key(source: Mapping[str, Any], target: dict[str, Any], source_key: str, target_key: str) -> None:
    if source_key in source and source[source_key] is not None:
        target[target_key] = source[source_key]


def _apply_mode(values: dict[str, Any], mode: Any) -> None:
    if mode is None:
        return
    normalized = str(mode).strip().lower()
    if normalized in {"cross_validation", "cross_validate", "cv", "kfold"}:
        values["train_val_only"] = False
        return
    if normalized in {"train_val_only", "train_val", "train_val_classifier"}:
        values["train_val_only"] = True
        return
    if normalized in {"train_val_kfold", "train_val_5fold"}:
        values["train_val_only"] = True
        values["train_val_folds"] = values.get("train_val_folds") or values.get("folds", 5)
        return
    raise ValueError(f"Unsupported cross-validation mode in YAML config: {mode!r}")


def _flat_overrides_from_yaml(mapping: Mapping[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}

    for key in _CONFIG_KEYS:
        _copy_key(mapping, values, key, key)

    data = _section(mapping, "data")
    _copy_key(data, values, "dir", "data_dir")
    _copy_key(data, values, "data_dir", "data_dir")

    output = _section(mapping, "output")
    _copy_key(output, values, "dir", "out_dir")
    _copy_key(output, values, "out_dir", "out_dir")

    runtime = _section(mapping, "runtime")
    for key in ("device", "num_workers", "seed"):
        _copy_key(runtime, values, key, key)

    model = _section(mapping, "model")
    _copy_key(model, values, "name", "model")
    for key in ("model", "pooling", "topk_patches", "unfreeze_last_layers"):
        _copy_key(model, values, key, key)

    encoder = _section(mapping, "encoder")
    _copy_key(encoder, values, "name", "model")
    for key in ("model", "pooling", "topk_patches", "unfreeze_last_layers"):
        _copy_key(encoder, values, key, key)

    folds_value = mapping.get("folds", {})
    if isinstance(folds_value, Mapping):
        for key in ("folds", "max_folds", "train_val_only", "train_val_folds", "val_fraction"):
            _copy_key(folds_value, values, key, key)
    elif folds_value is not None:
        values["folds"] = folds_value

    image = _section(mapping, "image")
    _copy_key(image, values, "size", "image_size")
    for key in ("image_size", "train_crop_scale_min"):
        _copy_key(image, values, key, key)

    augmentation = _section(mapping, "augmentation")
    _copy_key(augmentation, values, "size", "image_size")
    for key in ("image_size", "train_crop_scale_min"):
        _copy_key(augmentation, values, key, key)

    training = _section(mapping, "training")
    _copy_key(training, values, "epochs_requested", "epochs")
    for key in (
        "epochs",
        "batch_size",
        "samples_per_class",
        "batches_per_epoch",
        "lr",
        "backbone_lr",
        "unfreeze_last_layers",
        "weight_decay",
        "temperature",
        "supcon_weight",
        "ce_weight",
        "eval_interval",
        "patience",
        "classifier_only",
        "classifier_head",
        "arcface_s",
        "arcface_m",
        "cosface_s",
        "cosface_m",
        "cosine_s",
        "mlp_hidden_dim",
        "mlp_dropout",
        "subcenter_k",
        "subcenter_s",
        "subcenter_m",
        "classifier_val_fraction",
        "val_fraction",
        "train_val_folds",
    ):
        _copy_key(training, values, key, key)
    if "folds" in training and training["folds"] is not None:
        values["train_val_folds"] = training["folds"]

    classifier = _section(mapping, "classifier")
    _copy_key(classifier, values, "only", "classifier_only")
    _copy_key(classifier, values, "head", "classifier_head")
    for key in (
        "classifier_only",
        "classifier_head",
        "arcface_s",
        "arcface_m",
        "cosface_s",
        "cosface_m",
        "cosine_s",
        "mlp_hidden_dim",
        "mlp_dropout",
        "subcenter_k",
        "subcenter_s",
        "subcenter_m",
        "classifier_val_fraction",
    ):
        _copy_key(classifier, values, key, key)

    projector = _section(mapping, "projector")
    _copy_key(projector, values, "output_dim", "embedding_dim")
    for key in ("hidden_dim", "embedding_dim", "dropout"):
        _copy_key(projector, values, key, key)

    projection = _section(mapping, "projection")
    _copy_key(projection, values, "output_dim", "embedding_dim")
    for key in ("hidden_dim", "embedding_dim", "dropout"):
        _copy_key(projection, values, key, key)

    _apply_mode(values, mapping.get("mode"))
    _apply_mode(values, training.get("mode"))
    return values


def cross_validation_config_from_yaml(path: str | Path) -> CrossValidationConfig:
    import yaml

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected YAML config to be a mapping: {config_path}")

    values = cross_validation_config_to_flat_dict(default_cross_validation_config())
    values.update(_flat_overrides_from_yaml(data))
    return _config_from_flat_dict(values)


def cross_validation_config_from_namespace(
    args: argparse.Namespace,
    cli_override_dests: set[str] | None = None,
) -> CrossValidationConfig:
    if getattr(args, "config", None):
        values = cross_validation_config_to_flat_dict(cross_validation_config_from_yaml(args.config))
        namespace_values = _namespace_to_flat_dict(args)
        for key in sorted(cli_override_dests or set()):
            if key in namespace_values:
                values[key] = namespace_values[key]
        return _config_from_flat_dict(values)

    values = cross_validation_config_to_flat_dict(default_cross_validation_config())
    values.update(_namespace_to_flat_dict(args))
    return _config_from_flat_dict(values)


def coerce_cross_validation_config(config_or_args: CrossValidationConfig | argparse.Namespace) -> CrossValidationConfig:
    if isinstance(config_or_args, CrossValidationConfig):
        return config_or_args
    if isinstance(config_or_args, argparse.Namespace):
        return cross_validation_config_from_namespace(config_or_args)
    raise TypeError(f"Unsupported cross-validation config type: {type(config_or_args)!r}")
