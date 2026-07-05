import pytest
import torch

from screw_fewshot.models import build_classifier


@pytest.mark.parametrize(
    "head_type,kwargs",
    [
        ("linear", {}),
        ("mlp", {"mlp_hidden_dim": 8, "mlp_dropout": 0.0}),
        ("cosine", {"cosine_s": 16.0}),
        ("arcface", {"scale": 20.0, "margin": 0.1}),
        ("cosface", {"scale": 20.0, "margin": 0.1}),
        ("subcenter_arcface", {"subcenter_k": 2, "subcenter_s": 20.0, "subcenter_m": 0.1}),
    ],
)
def test_classifier_heads_forward_shape(head_type: str, kwargs: dict) -> None:
    classifier = build_classifier(4, 3, head_type=head_type, **kwargs)
    features = torch.randn(5, 4)
    labels = torch.tensor([0, 1, 2, 1, 0])

    train_logits = classifier(features, labels)
    eval_logits = classifier(features)

    assert train_logits.shape == (5, 3)
    assert eval_logits.shape == (5, 3)


def test_subcenter_arcface_validates_subcenter_count() -> None:
    with pytest.raises(ValueError, match="subcenters"):
        build_classifier(4, 3, head_type="subcenter_arcface", subcenter_k=0)
