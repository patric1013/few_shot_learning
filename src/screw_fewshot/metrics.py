from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def l2_normalize(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, eps)


def compute_prototypes(embeddings: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    embeddings = l2_normalize(embeddings)
    class_ids = np.array(sorted(set(labels.tolist())), dtype=np.int64)
    prototypes = []
    for class_id in class_ids:
        prototype = embeddings[labels == class_id].mean(axis=0, keepdims=True)
        prototypes.append(l2_normalize(prototype)[0])
    return np.stack(prototypes, axis=0), class_ids


def classify_with_prototypes(
    embeddings: np.ndarray,
    prototypes: np.ndarray,
    class_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    embeddings = l2_normalize(embeddings)
    prototypes = l2_normalize(prototypes)
    scores = embeddings @ prototypes.T
    best = np.argmax(scores, axis=1)
    return class_ids[best], scores


def leave_one_out_predictions(embeddings: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    embeddings = l2_normalize(embeddings)
    predictions = np.empty_like(labels)
    score_rows = []
    all_class_ids = np.array(sorted(set(labels.tolist())), dtype=np.int64)
    for idx in range(len(labels)):
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[idx] = False
        prototypes, class_ids = compute_prototypes(embeddings[train_mask], labels[train_mask])
        pred, scores = classify_with_prototypes(embeddings[idx : idx + 1], prototypes, class_ids)
        predictions[idx] = pred[0]

        full_scores = np.full(len(all_class_ids), np.nan, dtype=np.float64)
        for local_idx, class_id in enumerate(class_ids):
            full_idx = int(np.where(all_class_ids == class_id)[0][0])
            full_scores[full_idx] = scores[0, local_idx]
        score_rows.append(full_scores)

    return predictions, np.stack(score_rows, axis=0)


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(labels, predictions):
        matrix[int(true_label), int(pred_label)] += 1
    return matrix


def per_class_report(matrix: np.ndarray, class_names: list[str]) -> dict[str, dict[str, float]]:
    report: dict[str, dict[str, float]] = {}
    for idx, class_name in enumerate(class_names):
        tp = float(matrix[idx, idx])
        fp = float(matrix[:, idx].sum() - matrix[idx, idx])
        fn = float(matrix[idx, :].sum() - matrix[idx, idx])
        support = float(matrix[idx, :].sum())
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        report[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return report


def distance_stats(embeddings: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    embeddings = l2_normalize(embeddings)
    sim = embeddings @ embeddings.T
    dist = 1.0 - sim
    n = len(labels)
    same_values = []
    different_values = []
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == labels[j]:
                same_values.append(float(dist[i, j]))
            else:
                different_values.append(float(dist[i, j]))

    within_mean = float(np.mean(same_values)) if same_values else 0.0
    between_mean = float(np.mean(different_values)) if different_values else 0.0
    nearest_between = float(np.min(different_values)) if different_values else 0.0
    return {
        "within_class_mean_distance": within_mean,
        "between_class_mean_distance": between_mean,
        "nearest_interclass_distance": nearest_between,
        "margin_nearest_between_minus_within": nearest_between - within_mean,
    }


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    predictions: np.ndarray
    scores: np.ndarray
    confusion_matrix: np.ndarray
    per_class: dict[str, dict[str, float]]
    distances: dict[str, float]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "confusion_matrix": self.confusion_matrix.tolist(),
            "per_class": self.per_class,
            "distance_stats": self.distances,
        }


def evaluate_leave_one_out(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> EvaluationResult:
    predictions, scores = leave_one_out_predictions(embeddings, labels)
    matrix = confusion_matrix(labels, predictions, len(class_names))
    accuracy = float(np.mean(predictions == labels))
    return EvaluationResult(
        accuracy=accuracy,
        predictions=predictions,
        scores=scores,
        confusion_matrix=matrix,
        per_class=per_class_report(matrix, class_names),
        distances=distance_stats(embeddings, labels),
    )


def evaluate_train_test(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    class_names: list[str],
) -> EvaluationResult:
    prototypes, class_ids = compute_prototypes(train_embeddings, train_labels)
    predictions, scores = classify_with_prototypes(test_embeddings, prototypes, class_ids)
    matrix = confusion_matrix(test_labels, predictions, len(class_names))
    accuracy = float(np.mean(predictions == test_labels))
    combined_embeddings = np.concatenate([train_embeddings, test_embeddings], axis=0)
    combined_labels = np.concatenate([train_labels, test_labels], axis=0)
    return EvaluationResult(
        accuracy=accuracy,
        predictions=predictions,
        scores=scores,
        confusion_matrix=matrix,
        per_class=per_class_report(matrix, class_names),
        distances=distance_stats(combined_embeddings, combined_labels),
    )
