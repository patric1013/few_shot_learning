from __future__ import annotations

import os
from collections.abc import Mapping
from numbers import Number
from pathlib import Path
from typing import Any


def is_tracking_enabled() -> bool:
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


def _mlflow():
    if os.environ.get("MLFLOW_TRACKING_URI", "").startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    return mlflow


def configure(*, tracking_uri: str | None = None, experiment_name: str | None = None) -> None:
    if tracking_uri is not None:
        os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    if experiment_name is not None:
        os.environ["MLFLOW_EXPERIMENT_NAME"] = experiment_name
    if not is_tracking_enabled():
        return

    mlflow = _mlflow()
    if tracking_uri is not None:
        mlflow.set_tracking_uri(tracking_uri)
    if experiment_name is not None:
        mlflow.set_experiment(experiment_name)


def start_run(run_name: str | None = None, *, nested: bool = False) -> bool:
    if not is_tracking_enabled():
        return False
    _mlflow().start_run(run_name=run_name, nested=nested)
    return True


def end_run(active: bool) -> None:
    if active and is_tracking_enabled():
        _mlflow().end_run()


def _flatten(prefix: str, value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        flattened = {}
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(child_prefix, child))
        return flattened
    return {prefix: value}


def _param_value(value: Any) -> str | int | float | bool:
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    return str(value)


def log_params(params: Mapping[str, Any], *, prefix: str = "") -> None:
    if not is_tracking_enabled():
        return
    flattened = {key: _param_value(value) for key, value in _flatten(prefix, params).items()}
    if flattened:
        _mlflow().log_params(flattened)


def log_metrics(metrics: Mapping[str, Any], *, prefix: str = "") -> None:
    if not is_tracking_enabled():
        return
    numeric_metrics = {
        key: float(value)
        for key, value in _flatten(prefix, metrics).items()
        if isinstance(value, Number) and not isinstance(value, bool)
    }
    if numeric_metrics:
        _mlflow().log_metrics(numeric_metrics)


def log_artifact(path: str | Path, *, artifact_path: str | None = None) -> None:
    if not is_tracking_enabled():
        return
    artifact = Path(path)
    if artifact.exists():
        _mlflow().log_artifact(str(artifact), artifact_path=artifact_path)


def log_checkpoint_paths(paths: list[Path]) -> None:
    if not is_tracking_enabled():
        return
    params = {f"checkpoint.{path.stem}": str(path) for path in paths if path.exists()}
    if params:
        _mlflow().log_params(params)


def log_run_outputs(
    output_dir: str | Path,
    metrics: Mapping[str, Any] | None = None,
    *,
    checkpoint_paths: list[Path] | None = None,
) -> None:
    if not is_tracking_enabled():
        return

    out_dir = Path(output_dir)
    if metrics is not None:
        log_metrics(metrics)

    for name in (
        "config.yaml",
        "metrics.json",
        "training_history.json",
        "dataset_summary.json",
        "fold_splits.json",
        "cross_validation_summary.json",
        "train_val_summary.json",
        "train_val_5fold_summary.json",
    ):
        log_artifact(out_dir / name)

    for image_path in out_dir.glob("*confusion_matrix.png"):
        log_artifact(image_path, artifact_path="confusion_matrices")

    log_checkpoint_paths(checkpoint_paths or [])
