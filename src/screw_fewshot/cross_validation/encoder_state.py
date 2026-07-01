from __future__ import annotations

import torch

from ..models import DinoEncoder


def _trainable_encoder_state(encoder: DinoEncoder) -> dict[str, torch.Tensor]:
    trainable_names = {name for name, parameter in encoder.named_parameters() if parameter.requires_grad}
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in encoder.state_dict().items()
        if name in trainable_names
    }
