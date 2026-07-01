from __future__ import annotations

from pathlib import Path

import pytest

from screw_fewshot.config import (
    CrossValidationConfig,
    coerce_cross_validation_config,
    cross_validation_config_from_namespace,
)
from screw_fewshot.cross_validate_cli import build_parser


def test_cross_validation_config_defaults_match_cli_parser() -> None:
    args = build_parser().parse_args([])

    cfg = cross_validation_config_from_namespace(args)

    assert cfg.paths.data_dir == Path("dataset")
    assert cfg.paths.out_dir == Path("artifacts_5fold")
    assert cfg.runtime.device == "auto"
    assert cfg.runtime.num_workers == 0
    assert cfg.runtime.seed == 42
    assert cfg.encoder.model == "dinov2_vits14"
    assert cfg.encoder.pooling == "cls"
    assert cfg.encoder.topk_patches == 8
    assert cfg.encoder.unfreeze_last_layers == 0
    assert cfg.folding.folds == 5
    assert cfg.folding.max_folds is None
    assert cfg.folding.train_val_only is False
    assert cfg.folding.train_val_folds is None
    assert cfg.folding.val_fraction == pytest.approx(0.2)
    assert cfg.augmentation.image_size == 224
    assert cfg.augmentation.train_crop_scale_min == pytest.approx(0.92)
    assert cfg.training.epochs == 80
    assert cfg.training.batch_size == 24
    assert cfg.training.samples_per_class == 4
    assert cfg.training.batches_per_epoch == 4
    assert cfg.training.lr == pytest.approx(1e-3)
    assert cfg.training.backbone_lr == pytest.approx(1e-5)
    assert cfg.training.weight_decay == pytest.approx(1e-4)
    assert cfg.training.temperature == pytest.approx(0.07)
    assert cfg.training.supcon_weight == pytest.approx(1.0)
    assert cfg.training.ce_weight == pytest.approx(0.0)
    assert cfg.training.eval_interval == 5
    assert cfg.training.patience == 20
    assert cfg.classifier.classifier_only is False
    assert cfg.classifier.classifier_head == "linear"
    assert cfg.classifier.arcface_s == pytest.approx(30.0)
    assert cfg.classifier.arcface_m == pytest.approx(0.2)
    assert cfg.classifier.cosface_s == pytest.approx(30.0)
    assert cfg.classifier.cosface_m == pytest.approx(0.2)
    assert cfg.classifier.classifier_val_fraction == pytest.approx(0.0)
    assert cfg.projection.hidden_dim == 512
    assert cfg.projection.embedding_dim == 256
    assert cfg.projection.dropout == pytest.approx(0.1)


def test_cross_validation_config_maps_custom_cli_arguments() -> None:
    args = build_parser().parse_args(
        [
            "--data_dir",
            "New_dataset_20shot",
            "--out_dir",
            "runs/train_val/vitb14_arcface",
            "--model",
            "dinov2_vitb14",
            "--pooling",
            "cls_topk_attn",
            "--topk_patches",
            "12",
            "--folds",
            "3",
            "--max_folds",
            "2",
            "--train_val_only",
            "--train_val_folds",
            "4",
            "--val_fraction",
            "0.25",
            "--device",
            "cpu",
            "--image_size",
            "256",
            "--train_crop_scale_min",
            "0.8",
            "--epochs",
            "12",
            "--batch_size",
            "8",
            "--samples_per_class",
            "2",
            "--batches_per_epoch",
            "7",
            "--lr",
            "0.01",
            "--backbone_lr",
            "0.0002",
            "--unfreeze_last_layers",
            "1",
            "--weight_decay",
            "0.02",
            "--temperature",
            "0.05",
            "--supcon_weight",
            "0.7",
            "--ce_weight",
            "0.3",
            "--classifier_only",
            "--classifier_head",
            "arcface",
            "--arcface_s",
            "20",
            "--arcface_m",
            "0.4",
            "--cosface_s",
            "15",
            "--cosface_m",
            "0.15",
            "--classifier_val_fraction",
            "0.1",
            "--hidden_dim",
            "128",
            "--embedding_dim",
            "64",
            "--dropout",
            "0.25",
            "--eval_interval",
            "3",
            "--patience",
            "6",
            "--num_workers",
            "2",
            "--seed",
            "123",
        ]
    )

    cfg = cross_validation_config_from_namespace(args)

    assert cfg.data_dir == Path("New_dataset_20shot")
    assert cfg.out_dir == Path("runs/train_val/vitb14_arcface")
    assert cfg.model == "dinov2_vitb14"
    assert cfg.pooling == "cls_topk_attn"
    assert cfg.topk_patches == 12
    assert cfg.folds == 3
    assert cfg.max_folds == 2
    assert cfg.train_val_only is True
    assert cfg.train_val_folds == 4
    assert cfg.val_fraction == pytest.approx(0.25)
    assert cfg.device == "cpu"
    assert cfg.image_size == 256
    assert cfg.train_crop_scale_min == pytest.approx(0.8)
    assert cfg.epochs == 12
    assert cfg.batch_size == 8
    assert cfg.samples_per_class == 2
    assert cfg.batches_per_epoch == 7
    assert cfg.lr == pytest.approx(0.01)
    assert cfg.backbone_lr == pytest.approx(0.0002)
    assert cfg.unfreeze_last_layers == 1
    assert cfg.weight_decay == pytest.approx(0.02)
    assert cfg.temperature == pytest.approx(0.05)
    assert cfg.supcon_weight == pytest.approx(0.7)
    assert cfg.ce_weight == pytest.approx(0.3)
    assert cfg.classifier_only is True
    assert cfg.classifier_head == "arcface"
    assert cfg.arcface_s == pytest.approx(20.0)
    assert cfg.arcface_m == pytest.approx(0.4)
    assert cfg.cosface_s == pytest.approx(15.0)
    assert cfg.cosface_m == pytest.approx(0.15)
    assert cfg.classifier_val_fraction == pytest.approx(0.1)
    assert cfg.hidden_dim == 128
    assert cfg.embedding_dim == 64
    assert cfg.dropout == pytest.approx(0.25)
    assert cfg.eval_interval == 3
    assert cfg.patience == 6
    assert cfg.num_workers == 2
    assert cfg.seed == 123


def test_coerce_cross_validation_config_accepts_namespace_and_config() -> None:
    args = build_parser().parse_args(["--data_dir", "custom_dataset"])

    cfg = coerce_cross_validation_config(args)

    assert isinstance(cfg, CrossValidationConfig)
    assert cfg.data_dir == Path("custom_dataset")
    assert coerce_cross_validation_config(cfg) is cfg
