from __future__ import annotations

from pathlib import Path

import pytest

from screw_fewshot.config import (
    CrossValidationConfig,
    coerce_cross_validation_config,
    cross_validation_config_from_namespace,
    cross_validation_config_to_flat_dict,
)
from screw_fewshot.cross_validate_cli import build_parser, parse_config
from screw_fewshot.head_sweep_cli import build_head_sweep_plan
from screw_fewshot.unfreeze_sweep_cli import build_sweep_plan


def test_cross_validation_config_defaults_match_cli_parser() -> None:
    args = build_parser().parse_args([])

    cfg = cross_validation_config_from_namespace(args)

    assert cfg.paths.data_dir == Path("data/dataset")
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
    assert cfg.classifier.cosine_s == pytest.approx(30.0)
    assert cfg.classifier.mlp_hidden_dim == 512
    assert cfg.classifier.mlp_dropout == pytest.approx(0.1)
    assert cfg.classifier.subcenter_k == 3
    assert cfg.classifier.subcenter_s == pytest.approx(30.0)
    assert cfg.classifier.subcenter_m == pytest.approx(0.2)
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
            "--cosine_s",
            "18",
            "--mlp_hidden_dim",
            "96",
            "--mlp_dropout",
            "0.35",
            "--subcenter_k",
            "4",
            "--subcenter_s",
            "22",
            "--subcenter_m",
            "0.25",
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
    assert cfg.cosine_s == pytest.approx(18.0)
    assert cfg.mlp_hidden_dim == 96
    assert cfg.mlp_dropout == pytest.approx(0.35)
    assert cfg.subcenter_k == 4
    assert cfg.subcenter_s == pytest.approx(22.0)
    assert cfg.subcenter_m == pytest.approx(0.25)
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


def test_yaml_config_maps_nested_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        """
data:
  dir: data/new_dataset_20shot
model:
  name: dinov2_vitb14
  pooling: cls
  unfreeze_last_layers: 1
training:
  mode: train_val_only
  classifier_only: true
  classifier_head: arcface
  epochs: 80
  batch_size: 24
  lr: 0.001
  subcenter_k: 4
  val_fraction: 0.25
output:
  dir: runs/train_val/vitb14_arcface
""",
        encoding="utf-8",
    )

    cfg = parse_config(["--config", str(config_path)])

    assert cfg.data_dir == Path("data/new_dataset_20shot")
    assert cfg.out_dir == Path("runs/train_val/vitb14_arcface")
    assert cfg.model == "dinov2_vitb14"
    assert cfg.pooling == "cls"
    assert cfg.unfreeze_last_layers == 1
    assert cfg.train_val_only is True
    assert cfg.classifier_only is True
    assert cfg.classifier_head == "arcface"
    assert cfg.epochs == 80
    assert cfg.batch_size == 24
    assert cfg.lr == pytest.approx(0.001)
    assert cfg.subcenter_k == 4
    assert cfg.val_fraction == pytest.approx(0.25)


def test_cli_arguments_override_yaml_config(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        """
data:
  dir: data/new_dataset_20shot
model:
  name: dinov2_vitb14
training:
  mode: train_val_only
  classifier_only: true
  batch_size: 24
  lr: 0.001
output:
  dir: runs/from_yaml
""",
        encoding="utf-8",
    )

    cfg = parse_config(
        [
            "--config",
            str(config_path),
            "--model",
            "dinov2_vits14",
            "--batch_size",
            "8",
            "--lr",
            "0.02",
            "--no-classifier_only",
            "--no-train_val_only",
        ]
    )

    assert cfg.model == "dinov2_vits14"
    assert cfg.batch_size == 8
    assert cfg.lr == pytest.approx(0.02)
    assert cfg.classifier_only is False
    assert cfg.train_val_only is False
    assert cfg.out_dir == Path("runs/from_yaml")


def test_yaml_train_val_kfold_mode_uses_scalar_folds(tmp_path: Path) -> None:
    config_path = tmp_path / "train_val_kfold.yaml"
    config_path.write_text(
        """
data:
  dir: data/new_dataset
folds: 5
training:
  mode: train_val_kfold
  classifier_only: true
output:
  dir: runs/train_val/vitb14_cls_arcface_unfreeze2_5fold
""",
        encoding="utf-8",
    )

    cfg = parse_config(["--config", str(config_path)])

    assert cfg.train_val_only is True
    assert cfg.folds == 5
    assert cfg.train_val_folds == 5
    assert cfg.classifier_only is True


def test_equivalent_cli_and_yaml_inputs_produce_same_core_config(tmp_path: Path) -> None:
    config_path = tmp_path / "train_val_classifier.yaml"
    config_path.write_text(
        """
data:
  dir: data/new_dataset_20shot
model:
  name: dinov2_vitb14
  pooling: cls
  topk_patches: 8
  unfreeze_last_layers: 1
runtime:
  seed: 42
image:
  size: 224
training:
  mode: train_val_only
  classifier_only: true
  classifier_head: arcface
  epochs: 80
  batch_size: 24
  lr: 0.001
  val_fraction: 0.2
output:
  dir: runs/train_val/vitb14_arcface
""",
        encoding="utf-8",
    )
    cli_cfg = parse_config(
        [
            "--data_dir",
            "data/new_dataset_20shot",
            "--out_dir",
            "runs/train_val/vitb14_arcface",
            "--model",
            "dinov2_vitb14",
            "--pooling",
            "cls",
            "--topk_patches",
            "8",
            "--unfreeze_last_layers",
            "1",
            "--seed",
            "42",
            "--image_size",
            "224",
            "--train_val_only",
            "--classifier_only",
            "--classifier_head",
            "arcface",
            "--epochs",
            "80",
            "--batch_size",
            "24",
            "--lr",
            "0.001",
            "--val_fraction",
            "0.2",
        ]
    )
    yaml_cfg = parse_config(["--config", str(config_path)])

    core_keys = {
        "data_dir",
        "out_dir",
        "model",
        "pooling",
        "topk_patches",
        "unfreeze_last_layers",
        "seed",
        "image_size",
        "train_val_only",
        "classifier_only",
        "classifier_head",
        "epochs",
        "batch_size",
        "lr",
        "val_fraction",
    }
    cli_core = {key: cross_validation_config_to_flat_dict(cli_cfg)[key] for key in core_keys}
    yaml_core = {key: cross_validation_config_to_flat_dict(yaml_cfg)[key] for key in core_keys}
    assert yaml_core == cli_core


def test_unfreeze_sweep_plan_uses_cls_arcface_base_config(tmp_path: Path) -> None:
    config_path = tmp_path / "unfreeze_sweep.yaml"
    config_path.write_text(
        """
data:
  dir: data/new_dataset
model:
  name: dinov2_vitb14
  pooling: cls
  unfreeze_last_layers: 2
training:
  mode: train_val_kfold
  classifier_only: true
  classifier_head: arcface
  epochs: 80
output:
  dir: runs/train_val/vitb14_cls_arcface_unfreeze_sweep/unfreeze2
sweep:
  unfreeze_last_layers: [2, 3, 4]
  output_root: runs/train_val/vitb14_cls_arcface_unfreeze_sweep
""",
        encoding="utf-8",
    )

    plan = build_sweep_plan(config_path)

    assert plan.layers == (2, 3, 4)
    assert plan.out_root == Path("runs/train_val/vitb14_cls_arcface_unfreeze_sweep")
    assert [run.out_dir.name for run in plan.runs] == ["unfreeze2", "unfreeze3", "unfreeze4"]
    assert [run.config.unfreeze_last_layers for run in plan.runs] == [2, 3, 4]
    assert all(run.config.pooling == "cls" for run in plan.runs)
    assert all(run.config.classifier_head == "arcface" for run in plan.runs)


def test_unfreeze_sweep_cli_overrides_layers_and_output_root(tmp_path: Path) -> None:
    config_path = tmp_path / "unfreeze_sweep.yaml"
    config_path.write_text(
        """
data:
  dir: data/new_dataset
model:
  name: dinov2_vitb14
  pooling: cls
training:
  mode: train_val_kfold
  classifier_only: true
  classifier_head: arcface
output:
  dir: runs/from_yaml/unfreeze2
sweep:
  unfreeze_last_layers: [2, 3]
  output_root: runs/from_yaml
""",
        encoding="utf-8",
    )

    plan = build_sweep_plan(config_path, unfreeze_layers=[5, 6], out_root="runs/from_cli")

    assert plan.layers == (5, 6)
    assert plan.out_root == Path("runs/from_cli")
    assert [run.out_dir for run in plan.runs] == [
        Path("runs/from_cli/unfreeze5"),
        Path("runs/from_cli/unfreeze6"),
    ]


def test_head_sweep_plan_uses_config_heads_and_wandb_group(tmp_path: Path) -> None:
    config_path = tmp_path / "head_sweep.yaml"
    config_path.write_text(
        """
data:
  dir: data/new_dataset_20shot
model:
  name: dinov2_vitb14
  pooling: cls
  unfreeze_last_layers: 12
training:
  mode: cv
  classifier_only: true
  classifier_head: arcface
  classifier_val_fraction: 0.2
output:
  dir: artifacts/head_sweep/arcface
sweep:
  heads: [linear, subcenter_arcface]
  output_root: artifacts/head_sweep
  wandb_group: custom_group
""",
        encoding="utf-8",
    )

    plan = build_head_sweep_plan(config_path)

    assert plan.heads == ("linear", "subcenter_arcface")
    assert plan.wandb_group == "custom_group"
    assert [run.out_dir for run in plan.runs] == [
        Path("artifacts/head_sweep/linear"),
        Path("artifacts/head_sweep/subcenter_arcface"),
    ]
    assert [run.config.classifier_head for run in plan.runs] == ["linear", "subcenter_arcface"]
    assert all(run.config.unfreeze_last_layers == 12 for run in plan.runs)


def test_head_sweep_cli_overrides_heads_root_and_max_folds(tmp_path: Path) -> None:
    config_path = tmp_path / "head_sweep.yaml"
    config_path.write_text(
        """
data:
  dir: data/new_dataset_20shot
model:
  name: dinov2_vitb14
  pooling: cls
  unfreeze_last_layers: 12
training:
  mode: cv
  classifier_only: true
  classifier_head: arcface
output:
  dir: artifacts/from_yaml/arcface
sweep:
  heads: [linear, arcface]
  output_root: artifacts/from_yaml
""",
        encoding="utf-8",
    )

    plan = build_head_sweep_plan(
        config_path,
        heads=["mlp", "cosine"],
        out_root="artifacts/from_cli",
        max_folds=1,
        wandb_group="cli_group",
    )

    assert plan.heads == ("mlp", "cosine")
    assert plan.out_root == Path("artifacts/from_cli")
    assert plan.wandb_group == "cli_group"
    assert [run.config.max_folds for run in plan.runs] == [1, 1]
    assert [run.out_dir for run in plan.runs] == [
        Path("artifacts/from_cli/mlp"),
        Path("artifacts/from_cli/cosine"),
    ]
