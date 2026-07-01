from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data import BalancedBatchSampler, TwoCropDataset
from ..embedding import extract_embeddings
from ..losses import SupConLoss
from ..metrics import evaluate_leave_one_out
from ..models import DinoEncoder, ProjectorConfig, build_classifier, build_projector
from ..utils import write_json
from .classifier_config import _classifier_head_kwargs
from .classifier_eval import _classifier_report


def _train_projector_for_fold(
    *,
    encoder: DinoEncoder,
    train_records,
    class_names: list[str],
    eval_transform,
    train_transform,
    device: torch.device,
    args: argparse.Namespace,
    fold_dir: Path,
    fold_seed: int,
) -> tuple[torch.nn.Module, ProjectorConfig, torch.nn.Module | None, dict]:
    if args.supcon_weight == 0.0 and args.ce_weight == 0.0:
        raise ValueError("At least one of supcon_weight or ce_weight must be positive")

    labels_list = [record.label_idx for record in train_records]
    projector_config = ProjectorConfig(
        input_dim=encoder.output_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.embedding_dim,
        dropout=args.dropout,
    )
    projector = build_projector(projector_config).to(device)
    classifier = (
        build_classifier(
            args.embedding_dim,
            len(class_names),
            **_classifier_head_kwargs(args),
        ).to(device)
        if args.ce_weight > 0
        else None
    )
    supcon_criterion = SupConLoss(temperature=args.temperature)
    ce_criterion = torch.nn.CrossEntropyLoss()
    trainable_parameters = list(projector.parameters())
    if classifier is not None:
        trainable_parameters.extend(classifier.parameters())
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr, weight_decay=args.weight_decay)

    classes_per_batch = min(len(class_names), max(2, args.batch_size // args.samples_per_class))
    sampler = BalancedBatchSampler(
        labels_list,
        classes_per_batch=classes_per_batch,
        samples_per_class=args.samples_per_class,
        batches_per_epoch=args.batches_per_epoch,
        seed=fold_seed,
    )
    loader = DataLoader(
        TwoCropDataset(train_records, train_transform),
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    _, train_labels, _ = extract_embeddings(
        train_records,
        eval_transform,
        encoder,
        device,
        projector=None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        desc="fold train labels",
    )

    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        projector.train()
        if classifier is not None:
            classifier.train()
        losses = []
        supcon_losses = []
        ce_losses = []
        for view_a, view_b, batch_labels, _ in tqdm(loader, desc=f"fold epoch {epoch:03d}", leave=False):
            batch_labels = batch_labels.to(device)
            images = torch.cat([view_a, view_b], dim=0).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                features = encoder(images)
            projected_flat = projector(features)
            projected = torch.stack(projected_flat.chunk(2, dim=0), dim=1)
            loss = torch.zeros((), device=device)
            if args.supcon_weight > 0:
                supcon_loss = supcon_criterion(projected, batch_labels)
                loss = loss + args.supcon_weight * supcon_loss
                supcon_losses.append(float(supcon_loss.detach().cpu().item()))
            if classifier is not None and args.ce_weight > 0:
                ce_targets = batch_labels.repeat(2)
                logits = classifier(projected_flat, ce_targets)
                ce_loss = ce_criterion(logits, ce_targets)
                loss = loss + args.ce_weight * ce_loss
                ce_losses.append(float(ce_loss.detach().cpu().item()))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        mean_loss = float(np.mean(losses)) if losses else 0.0
        row = {"epoch": epoch, "loss": mean_loss}
        if supcon_losses:
            row["supcon_loss"] = float(np.mean(supcon_losses))
        if ce_losses:
            row["ce_loss"] = float(np.mean(ce_losses))
        should_eval = epoch == 1 or epoch % args.eval_interval == 0 or epoch == args.epochs
        if should_eval:
            train_projected, _, _ = extract_embeddings(
                train_records,
                eval_transform,
                encoder,
                device,
                projector=projector,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                desc=f"fold eval epoch {epoch:03d}",
            )
            train_result = evaluate_leave_one_out(train_projected, train_labels, class_names)
            margin = train_result.distances["margin_nearest_between_minus_within"]
            score = train_result.accuracy + 0.01 * margin
            row.update({"train_loo_accuracy": train_result.accuracy, "margin": margin, "score": score})
            classifier_train_accuracy = None
            if classifier is not None:
                classifier_train = _classifier_report(
                    classifier,
                    train_projected,
                    train_labels,
                    class_names,
                    device,
                    args.batch_size,
                )
                classifier_train_accuracy = classifier_train["accuracy"]
                score = classifier_train_accuracy + 0.01 * train_result.accuracy
                row.update({"classifier_train_accuracy": classifier_train_accuracy, "score": score})
            print(
                f"Epoch {epoch:03d} loss={mean_loss:.4f} "
                f"train_loo={train_result.accuracy:.4f} margin={margin:.4f}"
                + (f" classifier_train={classifier_train_accuracy:.4f}" if classifier_train_accuracy is not None else "")
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    "projector": {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()},
                    "classifier": (
                        {k: v.detach().cpu().clone() for k, v in classifier.state_dict().items()}
                        if classifier is not None
                        else None
                    ),
                }
        else:
            print(f"Epoch {epoch:03d} loss={mean_loss:.4f}")

        history.append(row)
        if best_state is not None and epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}")
            break

    if best_state is not None:
        projector.load_state_dict(best_state["projector"])
        if classifier is not None and best_state["classifier"] is not None:
            classifier.load_state_dict(best_state["classifier"])

    write_json(fold_dir / "training_history.json", history)
    return projector, projector_config, classifier, {"best_epoch": best_epoch, "history": history}
