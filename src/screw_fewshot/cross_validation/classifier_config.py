from __future__ import annotations

import argparse


def _classifier_head_kwargs(args: argparse.Namespace) -> dict:
    if args.classifier_head == "arcface":
        return {"head_type": args.classifier_head, "scale": args.arcface_s, "margin": args.arcface_m}
    if args.classifier_head == "cosface":
        return {"head_type": args.classifier_head, "scale": args.cosface_s, "margin": args.cosface_m}
    if args.classifier_head == "cosine":
        return {"head_type": args.classifier_head, "cosine_s": args.cosine_s}
    if args.classifier_head == "mlp":
        return {
            "head_type": args.classifier_head,
            "mlp_hidden_dim": args.mlp_hidden_dim,
            "mlp_dropout": args.mlp_dropout,
        }
    if args.classifier_head == "subcenter_arcface":
        return {
            "head_type": args.classifier_head,
            "subcenter_k": args.subcenter_k,
            "subcenter_s": args.subcenter_s,
            "subcenter_m": args.subcenter_m,
        }
    return {"head_type": args.classifier_head}

def _classifier_metadata(args: argparse.Namespace) -> dict:
    metadata = {"classifier_head": args.classifier_head}
    if args.classifier_head == "arcface":
        metadata.update({"arcface_s": args.arcface_s, "arcface_m": args.arcface_m})
    elif args.classifier_head == "cosface":
        metadata.update({"cosface_s": args.cosface_s, "cosface_m": args.cosface_m})
    elif args.classifier_head == "cosine":
        metadata.update({"cosine_s": args.cosine_s})
    elif args.classifier_head == "mlp":
        metadata.update({"mlp_hidden_dim": args.mlp_hidden_dim, "mlp_dropout": args.mlp_dropout})
    elif args.classifier_head == "subcenter_arcface":
        metadata.update(
            {
                "subcenter_k": args.subcenter_k,
                "subcenter_s": args.subcenter_s,
                "subcenter_m": args.subcenter_m,
            }
        )
    return metadata
