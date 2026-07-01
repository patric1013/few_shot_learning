from __future__ import annotations

import argparse


def _classifier_head_kwargs(args: argparse.Namespace) -> dict:
    if args.classifier_head == "cosface":
        return {"head_type": args.classifier_head, "scale": args.cosface_s, "margin": args.cosface_m}
    return {"head_type": args.classifier_head, "scale": args.arcface_s, "margin": args.arcface_m}

def _classifier_metadata(args: argparse.Namespace) -> dict:
    metadata = {"classifier_head": args.classifier_head}
    if args.classifier_head == "arcface":
        metadata.update({"arcface_s": args.arcface_s, "arcface_m": args.arcface_m})
    elif args.classifier_head == "cosface":
        metadata.update({"cosface_s": args.cosface_s, "cosface_m": args.cosface_m})
    return metadata
