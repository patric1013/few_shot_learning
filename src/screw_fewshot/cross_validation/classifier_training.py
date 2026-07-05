from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data import ImageDataset
from ..models import DinoEncoder, build_classifier
from ..utils import write_json
from .classifier_config import _classifier_head_kwargs
from .classifier_eval import _classifier_image_report
from .encoder_state import _trainable_encoder_state


def _train_classifier_for_fold(
    *,
    encoder: DinoEncoder,
    train_records,
    selection_records,
    selection_name: str,
    class_names: list[str],
    eval_transform,
    train_transform,
    device: torch.device,
    args: argparse.Namespace,
    fold_dir: Path,
    epoch_callback: Callable[[dict], None] | None = None,
) -> tuple[torch.nn.Module, dict]:
    if args.unfreeze_last_layers > 0:
        encoder.train()
    else:
        encoder.eval()
    classifier = build_classifier(
        encoder.output_dim,
        len(class_names),
        **_classifier_head_kwargs(args),
    ).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    param_groups = [{"params": classifier.parameters(), "lr": args.lr}]
    trainable_backbone_parameters = encoder.trainable_parameters()
    if trainable_backbone_parameters:
        param_groups.append({"params": trainable_backbone_parameters, "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    loader = DataLoader(
        ImageDataset(train_records, train_transform),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        classifier.train()
        if args.unfreeze_last_layers > 0:
            encoder.train()
        else:
            encoder.eval()
        losses = []
        for images, batch_labels, _ in tqdm(loader, desc=f"classifier epoch {epoch:03d}", leave=False):
            images = images.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            if args.unfreeze_last_layers > 0:
                features = encoder(images)
            else:
                with torch.no_grad():
                    features = encoder(images)
            logits = classifier(features, batch_labels)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        mean_loss = float(np.mean(losses)) if losses else 0.0
        row = {"epoch": epoch, "loss": mean_loss}
        should_eval = epoch == 1 or epoch % args.eval_interval == 0 or epoch == args.epochs
        if should_eval:
            selection_result = _classifier_image_report(
                encoder=encoder,
                classifier=classifier,
                records=selection_records,
                transform=eval_transform,
                class_names=class_names,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                desc=f"classifier eval epoch {epoch:03d}",
            )
            score = selection_result["accuracy"]
            selection_loss = selection_result["loss"]
            row.update(
                {
                    f"classifier_{selection_name}_accuracy": score,
                    f"classifier_{selection_name}_loss": selection_loss,
                    "score": score,
                }
            )
            print(
                f"Epoch {epoch:03d} loss={mean_loss:.4f} "
                f"classifier_{selection_name}={score:.4f} "
                f"classifier_{selection_name}_loss={selection_loss:.4f}"
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    "classifier": {k: v.detach().cpu().clone() for k, v in classifier.state_dict().items()},
                    "encoder": _trainable_encoder_state(encoder) if args.unfreeze_last_layers > 0 else None,
                }
        else:
            print(f"Epoch {epoch:03d} loss={mean_loss:.4f}")

        history.append(row)
        if epoch_callback is not None:
            epoch_callback(dict(row))
        if best_state is not None and epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}")
            break

    if best_state is not None:
        classifier.load_state_dict(best_state["classifier"])
        if best_state["encoder"] is not None:
            encoder.load_state_dict(best_state["encoder"], strict=False)

    write_json(fold_dir / "training_history.json", history)
    return classifier, {
        "best_epoch": best_epoch,
        "best_score": best_score,
        "selection_name": selection_name,
        "history": history,
    }
