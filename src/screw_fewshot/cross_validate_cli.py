from __future__ import annotations

import argparse
import sys

from .config import CrossValidationConfig, cross_validation_config_from_namespace


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run stratified k-fold train/test evaluation.")
    parser.add_argument("--config", default=None, help="YAML experiment config. CLI flags override config values.")
    parser.add_argument("--data_dir", default="data/dataset")
    parser.add_argument("--model", default="dinov2_vits14")
    parser.add_argument("--pooling", default="cls", choices=["cls", "mean", "cls_mean", "cls_topk_attn"])
    parser.add_argument("--topk_patches", type=int, default=8)
    parser.add_argument("--out_dir", default="artifacts_5fold")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max_folds", type=int, default=None)
    parser.add_argument("--train_val_only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train_val_folds", type=int, default=None)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--train_crop_scale_min", type=float, default=0.92)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--samples_per_class", type=int, default=4)
    parser.add_argument("--batches_per_epoch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone_lr", type=float, default=1e-5)
    parser.add_argument("--unfreeze_last_layers", type=int, default=0)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--supcon_weight", type=float, default=1.0)
    parser.add_argument("--ce_weight", type=float, default=0.0)
    parser.add_argument("--classifier_only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--classifier_head",
        default="linear",
        choices=["linear", "mlp", "cosine", "arcface", "cosface", "subcenter_arcface"],
    )
    parser.add_argument("--arcface_s", type=float, default=30.0)
    parser.add_argument("--arcface_m", type=float, default=0.2)
    parser.add_argument("--cosface_s", type=float, default=30.0)
    parser.add_argument("--cosface_m", type=float, default=0.2)
    parser.add_argument("--cosine_s", type=float, default=30.0)
    parser.add_argument("--mlp_hidden_dim", type=int, default=512)
    parser.add_argument("--mlp_dropout", type=float, default=0.1)
    parser.add_argument("--subcenter_k", type=int, default=3)
    parser.add_argument("--subcenter_s", type=float, default=30.0)
    parser.add_argument("--subcenter_m", type=float, default=0.2)
    parser.add_argument("--classifier_val_fraction", type=float, default=0.0)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _provided_cli_dests(parser: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    option_to_dest = {
        option: action.dest
        for action in parser._actions
        for option in action.option_strings
        if action.dest not in {"help", argparse.SUPPRESS}
    }
    provided = set()
    for token in argv:
        option = token.split("=", 1)[0]
        if option in option_to_dest:
            provided.add(option_to_dest[option])
    return provided


def parse_config(argv: list[str] | None = None) -> CrossValidationConfig:
    parser = build_parser()
    argv_list = list(sys.argv[1:] if argv is None else argv)
    provided_dests = _provided_cli_dests(parser, argv_list)
    args = parser.parse_args(argv_list)
    return cross_validation_config_from_namespace(args, cli_override_dests=provided_dests)


def main() -> None:
    config = parse_config()

    from .cross_validation.runners import run_cross_validation

    run_cross_validation(config)


if __name__ == "__main__":
    main()
