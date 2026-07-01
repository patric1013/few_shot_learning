from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from . import tracking
from .config import CrossValidationConfig, cross_validation_config_from_yaml
from .cross_validation.runners import run_cross_validation
from .utils import ensure_dir, read_json, read_yaml, write_json


DEFAULT_UNFREEZE_LAYERS = (2, 3, 4, 6)
SUMMARY_FILENAMES = (
    "train_val_5fold_summary.json",
    "train_val_summary.json",
    "cross_validation_summary.json",
)


@dataclass(frozen=True)
class SweepRun:
    unfreeze_last_layers: int
    out_dir: Path
    config: CrossValidationConfig


@dataclass(frozen=True)
class SweepPlan:
    base_config: CrossValidationConfig
    config_path: Path
    out_root: Path
    runs: tuple[SweepRun, ...]

    @property
    def layers(self) -> tuple[int, ...]:
        return tuple(run.unfreeze_last_layers for run in self.runs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep classifier unfreeze depth for cls + ArcFace experiments.")
    parser.add_argument(
        "--config",
        default="configs/train_val_classifier_vitb14_cls_arcface_unfreeze_sweep.yaml",
        help="Base YAML config. Optional sweep.* keys are read from the same file.",
    )
    parser.add_argument(
        "--unfreeze_layers",
        type=int,
        nargs="+",
        default=None,
        help="Override sweep.unfreeze_last_layers from the YAML config.",
    )
    parser.add_argument("--out_root", default=None, help="Override sweep.output_root from the YAML config.")
    parser.add_argument("--tracking_uri", default=None, help="Set MLFLOW_TRACKING_URI before running the sweep.")
    parser.add_argument("--experiment_name", default=None, help="Set the MLflow experiment name when tracking is enabled.")
    return parser


def _read_sweep_section(config_path: Path) -> Mapping[str, Any]:
    data = read_yaml(config_path) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected YAML config to be a mapping: {config_path}")
    sweep = data.get("sweep", {})
    if sweep is None:
        return {}
    if not isinstance(sweep, Mapping):
        raise ValueError("Expected YAML section 'sweep' to be a mapping")
    return sweep


def _coerce_layers(value: Any) -> tuple[int, ...]:
    if value is None:
        return DEFAULT_UNFREEZE_LAYERS
    if isinstance(value, int):
        raw_layers = [value]
    elif isinstance(value, (list, tuple)):
        raw_layers = list(value)
    else:
        raise ValueError("unfreeze layers must be an integer or a list of integers")

    layers: list[int] = []
    for raw_layer in raw_layers:
        layer = int(raw_layer)
        if layer < 0:
            raise ValueError("unfreeze layers must be >= 0")
        if layer not in layers:
            layers.append(layer)
    if not layers:
        raise ValueError("At least one unfreeze layer value is required")
    return tuple(layers)


def _default_out_root(base_config: CrossValidationConfig) -> Path:
    return base_config.out_dir.parent / f"{base_config.out_dir.name}_sweep"


def _validate_cls_arcface(config: CrossValidationConfig) -> None:
    if config.pooling != "cls":
        raise ValueError("Unfreeze sweep expects cls pooling")
    if not config.classifier_only:
        raise ValueError("Unfreeze sweep expects classifier_only training")
    if config.classifier_head != "arcface":
        raise ValueError("Unfreeze sweep expects an ArcFace classifier head")


def build_sweep_plan(
    config_path: str | Path,
    *,
    unfreeze_layers: list[int] | None = None,
    out_root: str | Path | None = None,
) -> SweepPlan:
    config_path = Path(config_path)
    base_config = cross_validation_config_from_yaml(config_path)
    _validate_cls_arcface(base_config)
    sweep = _read_sweep_section(config_path)

    layers = _coerce_layers(unfreeze_layers if unfreeze_layers is not None else sweep.get("unfreeze_last_layers"))
    root = Path(out_root or sweep.get("output_root") or _default_out_root(base_config))
    runs = []
    for layer in layers:
        run_out_dir = root / f"unfreeze{layer}"
        run_config = replace(
            base_config,
            paths=replace(base_config.paths, out_dir=run_out_dir),
            encoder=replace(base_config.encoder, unfreeze_last_layers=layer),
        )
        runs.append(SweepRun(unfreeze_last_layers=layer, out_dir=run_out_dir, config=run_config))
    return SweepPlan(base_config=base_config, config_path=config_path, out_root=root, runs=tuple(runs))


def _summary_path(out_dir: Path) -> Path:
    for name in SUMMARY_FILENAMES:
        path = out_dir / name
        if path.exists():
            return path
    expected = ", ".join(SUMMARY_FILENAMES)
    raise FileNotFoundError(f"Missing run summary in {out_dir}; expected one of: {expected}")


def _primary_metric(summary: Mapping[str, Any]) -> dict[str, Any]:
    for metric_name in (
        "classifier_val_accuracy",
        "classifier_test_accuracy",
        "projected_test_accuracy",
        "raw_test_accuracy",
    ):
        value = summary.get(metric_name)
        if value is None:
            continue
        if isinstance(value, Mapping):
            return {
                "primary_metric": metric_name,
                "primary_metric_mean": value.get("mean"),
                "primary_metric_std": value.get("std"),
            }
        return {
            "primary_metric": metric_name,
            "primary_metric_mean": value,
            "primary_metric_std": None,
        }
    return {"primary_metric": None, "primary_metric_mean": None, "primary_metric_std": None}


def _sweep_metric_logs(rows: list[dict[str, Any]]) -> dict[str, float]:
    metrics = {}
    for row in rows:
        metric_name = row.get("primary_metric")
        metric_mean = row.get("primary_metric_mean")
        metric_std = row.get("primary_metric_std")
        layer = row["unfreeze_last_layers"]
        if metric_name is None or metric_mean is None:
            continue
        metrics[f"unfreeze_{layer}.{metric_name}.mean"] = float(metric_mean)
        if metric_std is not None:
            metrics[f"unfreeze_{layer}.{metric_name}.std"] = float(metric_std)
    return metrics


def _best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    ranked = [row for row in rows if row.get("primary_metric_mean") is not None]
    if not ranked:
        return None
    return max(ranked, key=lambda row: float(row["primary_metric_mean"]))


def run_unfreeze_sweep(args: argparse.Namespace) -> None:
    tracking.configure(tracking_uri=args.tracking_uri, experiment_name=args.experiment_name)
    plan = build_sweep_plan(
        args.config,
        unfreeze_layers=args.unfreeze_layers,
        out_root=args.out_root,
    )
    start = time.time()
    ensure_dir(plan.out_root)

    print(
        "Running cls + ArcFace unfreeze sweep: "
        f"layers={list(plan.layers)} output={plan.out_root}"
    )
    parent_run = tracking.start_run(plan.out_root.name)
    tracking.log_params(
        {
            "sweep.kind": "unfreeze_last_layers",
            "sweep.config": str(plan.config_path),
            "sweep.layers": ",".join(str(layer) for layer in plan.layers),
            "sweep.output_root": str(plan.out_root),
        }
    )
    tracking.log_artifact(plan.config_path)

    rows: list[dict[str, Any]] = []
    summary_path = plan.out_root / "unfreeze_sweep_summary.json"
    try:
        for run in plan.runs:
            print(f"\n===== Unfreeze {run.unfreeze_last_layers} layers =====")
            run_cross_validation(
                run.config,
                run_name=f"unfreeze{run.unfreeze_last_layers}",
                nested=parent_run,
            )

            run_summary_path = _summary_path(run.out_dir)
            run_summary = read_json(run_summary_path)
            row = {
                "unfreeze_last_layers": run.unfreeze_last_layers,
                "out_dir": str(run.out_dir),
                "summary_path": str(run_summary_path),
                **_primary_metric(run_summary),
            }
            rows.append(row)
            write_json(
                summary_path,
                {
                    "method": "cls_arcface_unfreeze_sweep",
                    "config": str(plan.config_path),
                    "out_root": str(plan.out_root),
                    "runs": rows,
                    "best": _best_row(rows),
                    "runtime_seconds": time.time() - start,
                },
            )
    finally:
        if rows:
            tracking.log_artifact(summary_path)
            tracking.log_metrics(_sweep_metric_logs(rows))
        tracking.end_run(parent_run)

    print("\n===== Unfreeze sweep summary =====")
    best = _best_row(rows)
    if best is not None:
        print(
            "Best "
            f"{best['primary_metric']}: {float(best['primary_metric_mean']):.4f} "
            f"at unfreeze_last_layers={best['unfreeze_last_layers']}"
        )
    print(f"Saved sweep summary to: {summary_path}")


def main() -> None:
    run_unfreeze_sweep(build_parser().parse_args())


if __name__ == "__main__":
    main()
