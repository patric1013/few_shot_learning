import numpy as np
import pytest
import torch

from screw_fewshot.cross_validation.classifier_eval import _classifier_report


def test_classifier_report_includes_cross_entropy_loss() -> None:
    classifier = torch.nn.Linear(2, 2)
    with torch.no_grad():
        classifier.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        classifier.bias.zero_()

    embeddings = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int64)

    report = _classifier_report(
        classifier,
        embeddings,
        labels,
        ["a", "b"],
        torch.device("cpu"),
        batch_size=1,
    )

    assert report["accuracy"] == 1.0
    assert report["loss"] == pytest.approx(0.126928, rel=1e-5)
