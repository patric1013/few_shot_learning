from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def plot_confusion_matrix(matrix: np.ndarray, class_names: list[str], output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Leave-One-Out Confusion Matrix")

    max_value = matrix.max() if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > max_value / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _reduce_2d(embeddings: np.ndarray, seed: int) -> tuple[np.ndarray, str]:
    if len(embeddings) >= 6:
        perplexity = max(2, min(10, (len(embeddings) - 1) // 3))
        try:
            reduced = TSNE(
                n_components=2,
                perplexity=perplexity,
                init="pca",
                learning_rate="auto",
                random_state=seed,
            ).fit_transform(embeddings)
            return reduced, "t-SNE"
        except Exception:
            pass
    return PCA(n_components=2, random_state=seed).fit_transform(embeddings), "PCA"


def plot_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
    title: str,
    seed: int = 42,
) -> None:
    reduced, method = _reduce_2d(embeddings, seed)
    fig, ax = plt.subplots(figsize=(8, 7))
    for idx, class_name in enumerate(class_names):
        points = reduced[labels == idx]
        ax.scatter(points[:, 0], points[:, 1], label=class_name, s=42)
    ax.set_title(f"{title} ({method})")
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
