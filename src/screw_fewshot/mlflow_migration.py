from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import tracking


@dataclass(frozen=True)
class HistoricalExperiment:
    key: str
    run_name: str
    description: str
    output_dir: Path


DEFAULT_EXPERIMENTS = (
    HistoricalExperiment(
        key="cls_arcface_5fold",
        run_name="DINOv2-base cls ArcFace 5fold",
        description="DINOv2-base + cls + ArcFace, unfreeze2, 5-fold train/val.",
        output_dir=Path("runs/train_val/vitb14_cls_arcface_unfreeze2_5fold"),
    ),
    HistoricalExperiment(
        key="cls_classifier_5fold",
        run_name="DINOv2-base cls classifier 5fold",
        description="DINOv2-base + cls + linear classifier, unfreeze2, 5-fold train/val.",
        output_dir=Path(
            "artifacts_new_dataset_all_trainval_5fold_classifier_vitb14_unfreeze2_lr1e-5"
            "_snapshot_20260624_143827_run2"
        ),
    ),
    HistoricalExperiment(
        key="cls_topk_attn_arcface_5fold",
        run_name="DINOv2-base cls_topk_attn ArcFace 5fold",
        description="DINOv2-base + cls_topk_attn + ArcFace, unfreeze2, 5-fold train/val.",
        output_dir=Path("artifacts_new_dataset_trainval5_dinov2b14_224_cls_topk8_arcface_unfreeze2_lr1e-5"),
    ),
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fp:
        data = yaml.safe_load(fp) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def _mlflow():
    if os.environ.get("MLFLOW_TRACKING_URI", "").startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    return mlflow


def _normalise_tracking_uri(tracking_uri: str) -> str:
    if tracking_uri.startswith("file:"):
        return tracking_uri
    return f"file:{tracking_uri}"


def _set_tracking(tracking_uri: str, experiment_name: str) -> None:
    uri = _normalise_tracking_uri(tracking_uri)
    os.environ["MLFLOW_TRACKING_URI"] = uri
    mlflow = _mlflow()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)


def _existing_run_id(experiment: HistoricalExperiment, experiment_name: str) -> str | None:
    mlflow = _mlflow()
    current_experiment = mlflow.get_experiment_by_name(experiment_name)
    if current_experiment is None:
        return None
    query = (
        f"tags.`migration.source_dir` = '{experiment.output_dir.as_posix()}' "
        f"and tags.`migration.key` = '{experiment.key}'"
    )
    runs = mlflow.search_runs(
        experiment_ids=[current_experiment.experiment_id],
        filter_string=query,
        output_format="list",
    )
    if not runs:
        return None
    return runs[0].info.run_id


def _summary_metrics(summary: dict[str, Any]) -> dict[str, float]:
    accuracy = summary.get("classifier_val_accuracy", {})
    metrics: dict[str, float] = {}
    if isinstance(accuracy, dict):
        if "mean" in accuracy:
            metrics["classifier_val_accuracy_mean"] = float(accuracy["mean"])
        if "std" in accuracy:
            metrics["classifier_val_accuracy_std"] = float(accuracy["std"])
    return metrics


def _fold_dirs(output_dir: Path, completed_folds: int) -> list[Path]:
    return [output_dir / f"fold_{fold_idx}" for fold_idx in range(1, completed_folds + 1)]


def _log_common_artifacts(output_dir: Path) -> None:
    for name in ("label_map.json", "train_paths.json", "val_paths.json"):
        tracking.log_artifact(output_dir / name)


def _log_fold(fold_dir: Path, experiment: HistoricalExperiment) -> None:
    metrics = _read_json(fold_dir / "metrics.json")
    fold_idx = metrics.get("fold", fold_dir.name.removeprefix("fold_"))
    tracking.log_params(
        {
            "migration.key": experiment.key,
            "migration.source_dir": str(experiment.output_dir),
            "fold": fold_idx,
        }
    )
    tracking.log_run_outputs(fold_dir, metrics, checkpoint_paths=[fold_dir / "classifier.pt"])
    _log_common_artifacts(fold_dir)


def _derived_params(config: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    training = config.get("training", {})
    if not isinstance(training, dict):
        training = {}
    params: dict[str, Any] = {}
    if "classifier_head" not in config:
        params["classifier_head"] = summary.get("classifier_head") or training.get("classifier_head") or "linear"
    return params


def migrate_experiment(
    experiment: HistoricalExperiment,
    *,
    experiment_name: str,
    force: bool = False,
) -> str | None:
    output_dir = experiment.output_dir
    if not output_dir.exists():
        raise FileNotFoundError(f"Missing experiment directory: {output_dir}")

    summary_path = output_dir / "train_val_5fold_summary.json"
    config_path = output_dir / "config.yaml"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config file: {config_path}")

    if not force:
        run_id = _existing_run_id(experiment, experiment_name)
        if run_id is not None:
            return None

    config = _read_yaml(config_path)
    summary = _read_json(summary_path)
    completed_folds = int(summary.get("completed_folds") or config.get("completed_folds") or config.get("folds") or 5)

    mlflow = _mlflow()
    with mlflow.start_run(run_name=experiment.run_name) as parent:
        mlflow.set_tags(
            {
                "migration.key": experiment.key,
                "migration.source_dir": output_dir.as_posix(),
                "migration.description": experiment.description,
                "run.kind": "historical_experiment",
            }
        )
        tracking.log_params(config)
        tracking.log_params(_derived_params(config, summary))
        tracking.log_params(
            {
                "migration.key": experiment.key,
                "migration.source_dir": str(output_dir),
                "output_dir": str(output_dir),
                "description": experiment.description,
            }
        )
        tracking.log_run_outputs(output_dir, summary)
        tracking.log_metrics(_summary_metrics(summary))
        _log_common_artifacts(output_dir)

        for fold_dir in _fold_dirs(output_dir, completed_folds):
            if not (fold_dir / "metrics.json").exists():
                continue
            with mlflow.start_run(run_name=f"{experiment.key}/fold_{fold_dir.name.removeprefix('fold_')}", nested=True):
                _log_fold(fold_dir, experiment)

        return parent.info.run_id


def migrate_default_experiments(*, tracking_uri: str, experiment_name: str, force: bool = False) -> dict[str, str | None]:
    _set_tracking(tracking_uri, experiment_name)
    results = {}
    for experiment in DEFAULT_EXPERIMENTS:
        results[experiment.key] = migrate_experiment(
            experiment,
            experiment_name=experiment_name,
            force=force,
        )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Migrate selected historical 5-fold experiment outputs into MLflow.")
    parser.add_argument("--tracking-uri", default="file:./mlruns")
    parser.add_argument("--experiment-name", default="screw_fewshot")
    parser.add_argument("--force", action="store_true", help="Create new MLflow runs even if matching migrated runs exist.")
    parser.add_argument("--dry-run", action="store_true", help="Print the experiments that would be migrated.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        for experiment in DEFAULT_EXPERIMENTS:
            print(f"{experiment.key}: {experiment.output_dir}")
        return

    results = migrate_default_experiments(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        force=args.force,
    )
    for key, run_id in results.items():
        status = f"logged run {run_id}" if run_id else "skipped existing run"
        print(f"{key}: {status}")


if __name__ == "__main__":
    main()
