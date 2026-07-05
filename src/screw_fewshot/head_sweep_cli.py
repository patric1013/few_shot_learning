from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from .config import CrossValidationConfig, cross_validation_config_from_yaml, cross_validation_config_to_flat_dict
from .cross_validation.runners import run_cross_validation
from .utils import ensure_dir, read_json, read_yaml, write_json


DEFAULT_HEADS = ("linear", "mlp", "cosine", "arcface", "cosface", "subcenter_arcface")
SUMMARY_FILENAME = "cross_validation_summary.json"
DEFAULT_CONFIG = "configs/dinov2_vitb14/cls_head_sweep_unfreeze12_20shot.yaml"


@dataclass(frozen=True)
class HeadSweepRun:
    head: str
    out_dir: Path
    config: CrossValidationConfig


@dataclass(frozen=True)
class HeadSweepPlan:
    base_config: CrossValidationConfig
    config_path: Path
    out_root: Path
    heads: tuple[str, ...]
    wandb_group: str
    runs: tuple[HeadSweepRun, ...]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep classifier heads for DINOv2 few-shot CV.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML sweep config.")
    parser.add_argument("--heads", nargs="+", default=None, help="Override sweep.heads from YAML.")
    parser.add_argument("--out_root", default=None, help="Override sweep.output_root from YAML.")
    parser.add_argument("--max_folds", type=int, default=None, help="Override max_folds for smoke runs.")
    parser.add_argument("--wandb_project", default="screw-fewshot")
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--wandb_group", default=None)
    parser.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default="online")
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


def _coerce_heads(value: Any) -> tuple[str, ...]:
    if value is None:
        raw_heads = list(DEFAULT_HEADS)
    elif isinstance(value, str):
        raw_heads = [value]
    elif isinstance(value, (list, tuple)):
        raw_heads = list(value)
    else:
        raise ValueError("heads must be a string or list of strings")

    heads: list[str] = []
    valid = set(DEFAULT_HEADS)
    for raw_head in raw_heads:
        head = str(raw_head).strip()
        if head not in valid:
            raise ValueError(f"Unsupported classifier head {head!r}; expected one of: {', '.join(DEFAULT_HEADS)}")
        if head not in heads:
            heads.append(head)
    if not heads:
        raise ValueError("At least one classifier head is required")
    return tuple(heads)


def _default_out_root(base_config: CrossValidationConfig) -> Path:
    return base_config.out_dir.parent / "cls_head_sweep_unfreeze12_20shot"


def _default_wandb_group(out_root: Path) -> str:
    return out_root.name


def _validate_base_config(config: CrossValidationConfig) -> None:
    if not config.classifier_only:
        raise ValueError("Head sweep expects classifier_only training")
    if config.train_val_only:
        raise ValueError("Head sweep expects full train/test cross-validation, not train_val_only")
    if config.pooling != "cls":
        raise ValueError("Head sweep plan is fixed to cls pooling")
    if config.unfreeze_last_layers != 12:
        raise ValueError("Head sweep plan expects unfreeze_last_layers=12")


def build_head_sweep_plan(
    config_path: str | Path,
    *,
    heads: list[str] | None = None,
    out_root: str | Path | None = None,
    max_folds: int | None = None,
    wandb_group: str | None = None,
) -> HeadSweepPlan:
    config_path = Path(config_path)
    base_config = cross_validation_config_from_yaml(config_path)
    _validate_base_config(base_config)
    sweep = _read_sweep_section(config_path)

    resolved_heads = _coerce_heads(heads if heads is not None else sweep.get("heads"))
    root = Path(out_root or sweep.get("output_root") or _default_out_root(base_config))
    group = wandb_group or sweep.get("wandb_group") or _default_wandb_group(root)
    runs = []
    for head in resolved_heads:
        run_out_dir = root / head
        run_config = replace(
            base_config,
            paths=replace(base_config.paths, out_dir=run_out_dir),
            folding=replace(
                base_config.folding,
                max_folds=max_folds if max_folds is not None else base_config.max_folds,
            ),
            classifier=replace(base_config.classifier, classifier_head=head),
        )
        runs.append(HeadSweepRun(head=head, out_dir=run_out_dir, config=run_config))
    return HeadSweepPlan(
        base_config=base_config,
        config_path=config_path,
        out_root=root,
        heads=resolved_heads,
        wandb_group=str(group),
        runs=tuple(runs),
    )


def _has_wandb_credentials() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    netrc_path = Path.home() / ".netrc"
    if netrc_path.exists() and "api.wandb.ai" in netrc_path.read_text(encoding="utf-8", errors="ignore"):
        return True
    settings_path = Path.home() / ".config" / "wandb" / "settings"
    return settings_path.exists() and "api_key" in settings_path.read_text(encoding="utf-8", errors="ignore")


def _import_wandb(mode: str):
    if mode == "disabled":
        return None
    try:
        import wandb
    except ModuleNotFoundError as exc:
        raise RuntimeError("W&B logging requested but wandb is not installed. Install with: pip install 'wandb>=0.17'") from exc
    if mode == "online" and not _has_wandb_credentials():
        raise RuntimeError("W&B online logging requires `wandb login` or WANDB_API_KEY before running the sweep")
    return wandb


def _wandb_config(config: CrossValidationConfig, *, head: str, out_dir: Path) -> dict[str, Any]:
    values = cross_validation_config_to_flat_dict(config)
    values.update({"sweep.head": head, "sweep.out_dir": str(out_dir)})
    return {key: str(value) if isinstance(value, Path) else value for key, value in values.items()}


class WandbHeadRun:
    def __init__(
        self,
        *,
        wandb,
        project: str,
        entity: str | None,
        group: str,
        mode: str,
        head: str,
        config: CrossValidationConfig,
        out_dir: Path,
    ) -> None:
        self.wandb = wandb
        self.head = head
        self.out_dir = out_dir
        self.run = None
        if wandb is None:
            return
        self.run = wandb.init(
            project=project,
            entity=entity,
            group=group,
            name=f"unfreeze{config.unfreeze_last_layers}_{head}",
            job_type="head_cv",
            mode=mode,
            config=_wandb_config(config, head=head, out_dir=out_dir),
        )
        for fold_idx in range(1, config.folds + 1):
            wandb.define_metric(f"fold_{fold_idx}/epoch")
            wandb.define_metric(f"fold_{fold_idx}/*", step_metric=f"fold_{fold_idx}/epoch")

    def log_epoch(self, fold_idx: int, row: Mapping[str, Any]) -> None:
        if self.run is None:
            return
        epoch = int(row["epoch"])
        metrics = {
            f"fold_{fold_idx}/epoch": epoch,
            f"fold_{fold_idx}/train/loss": row.get("loss"),
        }
        for split in ("val", "train"):
            acc_key = f"classifier_{split}_accuracy"
            loss_key = f"classifier_{split}_loss"
            if acc_key in row:
                metrics[f"fold_{fold_idx}/{split}/accuracy"] = row[acc_key]
            if loss_key in row:
                metrics[f"fold_{fold_idx}/{split}/loss"] = row[loss_key]
        self.wandb.log({key: value for key, value in metrics.items() if value is not None})

    def log_fold(self, fold_idx: int, fold_report: Mapping[str, Any]) -> None:
        if self.run is None:
            return
        classifier_test = fold_report.get("classifier_test") or {}
        metrics = {
            f"fold_{fold_idx}/best_epoch": fold_report.get("best_epoch"),
            f"fold_{fold_idx}/test/loss": classifier_test.get("loss"),
            f"fold_{fold_idx}/test/accuracy": classifier_test.get("accuracy"),
        }
        self.wandb.log({key: value for key, value in metrics.items() if value is not None})

    def finish(self, summary: Mapping[str, Any]) -> None:
        if self.run is None:
            return
        accuracy = summary.get("classifier_test_accuracy") or {}
        fold_details = summary.get("folds_detail") or []
        fold_accuracies = [
            float((fold.get("classifier_test") or {}).get("accuracy"))
            for fold in fold_details
            if (fold.get("classifier_test") or {}).get("accuracy") is not None
        ]
        if isinstance(accuracy, Mapping):
            if accuracy.get("mean") is not None:
                self.run.summary["classifier_test_accuracy_mean"] = float(accuracy["mean"])
            if accuracy.get("std") is not None:
                self.run.summary["classifier_test_accuracy_std"] = float(accuracy["std"])
        if fold_accuracies:
            self.run.summary["best_fold_accuracy"] = max(fold_accuracies)
            self.run.summary["worst_fold_accuracy"] = min(fold_accuracies)
        self.run.summary["completed_folds"] = int(summary.get("completed_folds") or len(fold_details))
        self._log_tables(summary)
        self._log_artifacts()
        self.run.finish()

    def _log_tables(self, summary: Mapping[str, Any]) -> None:
        fold_table = self.wandb.Table(
            columns=[
                "head",
                "fold",
                "best_epoch",
                "train_size",
                "classifier_train_size",
                "classifier_val_size",
                "test_size",
                "test_loss",
                "test_accuracy",
            ]
        )
        epoch_table = self.wandb.Table(
            columns=["head", "fold", "epoch", "train_loss", "val_loss", "val_accuracy", "best_epoch"]
        )

        for fold in summary.get("folds_detail") or []:
            fold_idx = int(fold["fold"])
            classifier_test = fold.get("classifier_test") or {}
            best_epoch = fold.get("best_epoch")
            fold_table.add_data(
                self.head,
                fold_idx,
                best_epoch,
                fold.get("train_size"),
                fold.get("classifier_train_size"),
                fold.get("classifier_val_size"),
                fold.get("test_size"),
                classifier_test.get("loss"),
                classifier_test.get("accuracy"),
            )
            history_path = self.out_dir / f"fold_{fold_idx}" / "training_history.json"
            if not history_path.exists():
                continue
            for row in read_json(history_path):
                epoch_table.add_data(
                    self.head,
                    fold_idx,
                    row.get("epoch"),
                    row.get("loss"),
                    row.get("classifier_val_loss"),
                    row.get("classifier_val_accuracy"),
                    best_epoch,
                )

        self.wandb.log({"fold_summary": fold_table, "epoch_history": epoch_table})

    def _log_artifacts(self) -> None:
        artifact = self.wandb.Artifact(f"{self.run.name}-outputs", type="cv_outputs")
        for name in ("config.yaml", "dataset_summary.json", "fold_splits.json", SUMMARY_FILENAME):
            path = self.out_dir / name
            if path.exists():
                artifact.add_file(str(path))
        self.run.log_artifact(artifact)


def _primary_metric(summary: Mapping[str, Any]) -> dict[str, Any]:
    value = summary.get("classifier_test_accuracy") or {}
    if isinstance(value, Mapping):
        return {
            "primary_metric": "classifier_test_accuracy",
            "primary_metric_mean": value.get("mean"),
            "primary_metric_std": value.get("std"),
        }
    return {"primary_metric": None, "primary_metric_mean": None, "primary_metric_std": None}


def _best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    ranked = [row for row in rows if row.get("primary_metric_mean") is not None]
    if not ranked:
        return None
    return max(ranked, key=lambda row: float(row["primary_metric_mean"]))


def _log_wandb_summary_run(
    *,
    wandb,
    project: str,
    entity: str | None,
    group: str,
    mode: str,
    summary_path: Path,
    rows: list[dict[str, Any]],
) -> None:
    if wandb is None:
        return
    run = wandb.init(
        project=project,
        entity=entity,
        group=group,
        name=f"{group}_summary",
        job_type="head_sweep_summary",
        mode=mode,
    )
    table = wandb.Table(
        columns=[
            "head",
            "primary_metric",
            "primary_metric_mean",
            "primary_metric_std",
            "out_dir",
            "summary_path",
        ]
    )
    for row in rows:
        table.add_data(
            row["head"],
            row.get("primary_metric"),
            row.get("primary_metric_mean"),
            row.get("primary_metric_std"),
            row.get("out_dir"),
            row.get("summary_path"),
        )
    run.log({"head_sweep_summary": table})
    if rows:
        best = _best_row(rows)
        if best is not None:
            run.summary["best_head"] = best["head"]
            run.summary["best_primary_metric_mean"] = best["primary_metric_mean"]
    artifact = wandb.Artifact(f"{group}-summary", type="head_sweep_summary")
    artifact.add_file(str(summary_path))
    run.log_artifact(artifact)
    run.finish()


def run_head_sweep(args: argparse.Namespace) -> None:
    wandb = _import_wandb(args.wandb_mode)
    plan = build_head_sweep_plan(
        args.config,
        heads=args.heads,
        out_root=args.out_root,
        max_folds=args.max_folds,
        wandb_group=args.wandb_group,
    )
    ensure_dir(plan.out_root)
    start = time.time()
    rows: list[dict[str, Any]] = []
    summary_path = plan.out_root / "head_sweep_summary.json"

    print(f"Running classifier head sweep: heads={list(plan.heads)} output={plan.out_root}")
    for run in plan.runs:
        print(f"\n===== Head: {run.head} =====")
        wandb_run = WandbHeadRun(
            wandb=wandb,
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=plan.wandb_group,
            mode=args.wandb_mode,
            head=run.head,
            config=run.config,
            out_dir=run.out_dir,
        )
        run_cross_validation(
            run.config,
            epoch_callback=wandb_run.log_epoch,
            fold_callback=wandb_run.log_fold,
        )
        run_summary_path = run.out_dir / SUMMARY_FILENAME
        run_summary = read_json(run_summary_path)
        wandb_run.finish(run_summary)
        row = {
            "head": run.head,
            "out_dir": str(run.out_dir),
            "summary_path": str(run_summary_path),
            **_primary_metric(run_summary),
        }
        rows.append(row)
        write_json(
            summary_path,
            {
                "method": "classifier_head_sweep",
                "config": str(plan.config_path),
                "out_root": str(plan.out_root),
                "wandb_project": args.wandb_project,
                "wandb_entity": args.wandb_entity,
                "wandb_group": plan.wandb_group,
                "runs": rows,
                "best": _best_row(rows),
                "runtime_seconds": time.time() - start,
            },
        )

    _log_wandb_summary_run(
        wandb=wandb,
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=plan.wandb_group,
        mode=args.wandb_mode,
        summary_path=summary_path,
        rows=rows,
    )

    print("\n===== Head sweep summary =====")
    best = _best_row(rows)
    if best is not None:
        print(
            f"Best {best['primary_metric']}: {float(best['primary_metric_mean']):.4f} "
            f"with head={best['head']}"
        )
    print(f"Saved head sweep summary to: {summary_path}")


def main() -> None:
    run_head_sweep(build_parser().parse_args())


if __name__ == "__main__":
    main()
