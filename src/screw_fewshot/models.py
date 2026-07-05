from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from .constants import MODEL_ALIASES


def resolve_model_name(model_name: str) -> str:
    return MODEL_ALIASES.get(model_name, model_name)


class DinoEncoder(nn.Module):
    VALID_POOLING = {"cls", "mean", "cls_mean", "cls_topk_attn"}

    def __init__(
        self,
        model_name: str,
        pooling: str = "cls",
        trainable_layers: int = 0,
        topk_patches: int = 8,
    ) -> None:
        super().__init__()
        if pooling not in self.VALID_POOLING:
            raise ValueError(f"pooling must be one of: {', '.join(sorted(self.VALID_POOLING))}")
        if topk_patches < 1:
            raise ValueError("topk_patches must be >= 1")

        self.requested_model_name = model_name
        self.model_name = resolve_model_name(model_name)
        self.pooling = pooling
        self.topk_patches = topk_patches
        self.trainable_layers = trainable_layers
        self.model = AutoModel.from_pretrained(self.model_name)
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        if trainable_layers < 0:
            raise ValueError("trainable_layers must be >= 0")
        if trainable_layers:
            self.unfreeze_last_layers(trainable_layers)
        else:
            self.model.eval()

        hidden_size = int(self.model.config.hidden_size)
        self.output_dim = hidden_size * 2 if pooling in {"cls_mean", "cls_topk_attn"} else hidden_size

    def unfreeze_last_layers(self, layer_count: int) -> None:
        layers = getattr(getattr(self.model, "encoder", None), "layer", None)
        if layers is None:
            raise ValueError("This DINO model does not expose encoder.layer for partial unfreezing")
        if layer_count > len(layers):
            raise ValueError(f"Cannot unfreeze {layer_count} layers; model only has {len(layers)} layers")

        for layer in layers[-layer_count:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        if hasattr(self.model, "layernorm"):
            for parameter in self.model.layernorm.parameters():
                parameter.requires_grad = True

    def trainable_parameters(self):
        return [parameter for parameter in self.model.parameters() if parameter.requires_grad]

    def _last_layer_cls_to_patch_attention(self, outputs) -> torch.Tensor:
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None or len(hidden_states) < 2:
            raise RuntimeError("cls_topk_attn pooling requires hidden states, but none were returned")

        layers = getattr(getattr(self.model, "encoder", None), "layer", None)
        if layers is None:
            raise RuntimeError("cls_topk_attn pooling requires a DINO encoder with encoder.layer")
        last_layer = layers[-1]
        self_attention = last_layer.attention.attention
        hidden_states_norm = last_layer.norm1(hidden_states[-2])

        batch_size = hidden_states_norm.shape[0]
        new_shape = batch_size, -1, self_attention.num_attention_heads, self_attention.attention_head_size
        query_layer = self_attention.query(hidden_states_norm).view(*new_shape).transpose(1, 2)
        key_layer = self_attention.key(hidden_states_norm).view(*new_shape).transpose(1, 2)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) * self_attention.scaling
        attention_probs = torch.softmax(attention_scores, dim=-1)
        return attention_probs[:, :, 0, 1:].mean(dim=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        outputs = self.model(pixel_values=images, output_hidden_states=self.pooling == "cls_topk_attn")
        tokens = outputs.last_hidden_state
        cls_token = tokens[:, 0]
        patch_mean = tokens[:, 1:].mean(dim=1)
        if self.pooling == "cls":
            return cls_token
        if self.pooling == "mean":
            return patch_mean
        if self.pooling == "cls_topk_attn":
            patch_tokens = tokens[:, 1:]
            cls_to_patch = self._last_layer_cls_to_patch_attention(outputs)
            k = min(self.topk_patches, patch_tokens.shape[1])
            topk_indices = cls_to_patch.topk(k=k, dim=1).indices
            gather_indices = topk_indices.unsqueeze(-1).expand(-1, -1, patch_tokens.shape[-1])
            topk_patch_mean = torch.gather(patch_tokens, dim=1, index=gather_indices).mean(dim=1)
            return torch.cat([cls_token, topk_patch_mean], dim=1)
        return torch.cat([cls_token, patch_mean], dim=1)


class ProjectionHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        output_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(features), dim=-1)


@dataclass(frozen=True)
class ProjectorConfig:
    input_dim: int
    hidden_dim: int = 512
    output_dim: int = 256
    dropout: float = 0.1


def build_projector(config: ProjectorConfig) -> ProjectionHead:
    return ProjectionHead(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        output_dim=config.output_dim,
        dropout=config.dropout,
    )


class ClassificationHead(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, features: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        return self.linear(features)


class MLPClassificationHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1")
        if dropout < 0:
            raise ValueError("dropout must be >= 0")

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(features)


class CosineClassificationHead(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, *, scale: float = 30.0) -> None:
        super().__init__()
        if scale <= 0:
            raise ValueError("scale must be > 0")

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(num_classes, input_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cosine = F.linear(F.normalize(features, dim=1), F.normalize(self.weight, dim=1))
        return cosine * self.scale


class MarginClassificationHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        margin_type: str,
        scale: float = 30.0,
        margin: float = 0.2,
    ) -> None:
        super().__init__()
        if margin_type not in {"arcface", "cosface"}:
            raise ValueError("margin_type must be one of: arcface, cosface")
        if scale <= 0:
            raise ValueError("scale must be > 0")
        if margin < 0:
            raise ValueError("margin must be >= 0")

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.margin_type = margin_type
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes, input_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cosine = F.linear(F.normalize(features, dim=1), F.normalize(self.weight, dim=1))
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        if labels is None:
            return cosine * self.scale

        if self.margin_type == "arcface":
            target_logits = torch.cos(torch.acos(cosine) + self.margin)
        else:
            target_logits = cosine - self.margin

        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(dtype=cosine.dtype, device=cosine.device)
        logits = cosine * (1.0 - one_hot) + target_logits * one_hot
        return logits * self.scale


class SubCenterArcFaceHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        subcenters: int = 3,
        scale: float = 30.0,
        margin: float = 0.2,
    ) -> None:
        super().__init__()
        if subcenters < 1:
            raise ValueError("subcenters must be >= 1")
        if scale <= 0:
            raise ValueError("scale must be > 0")
        if margin < 0:
            raise ValueError("margin must be >= 0")

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.subcenters = subcenters
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes * subcenters, input_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cosine = F.linear(F.normalize(features, dim=1), F.normalize(self.weight, dim=1))
        cosine = cosine.view(-1, self.num_classes, self.subcenters).max(dim=2).values
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        if labels is None:
            return cosine * self.scale

        target_logits = torch.cos(torch.acos(cosine) + self.margin)
        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(dtype=cosine.dtype, device=cosine.device)
        logits = cosine * (1.0 - one_hot) + target_logits * one_hot
        return logits * self.scale


def build_classifier(
    input_dim: int,
    num_classes: int,
    *,
    head_type: str = "linear",
    scale: float = 30.0,
    margin: float = 0.2,
    cosine_s: float = 30.0,
    mlp_hidden_dim: int = 512,
    mlp_dropout: float = 0.1,
    subcenter_k: int = 3,
    subcenter_s: float = 30.0,
    subcenter_m: float = 0.2,
) -> nn.Module:
    if head_type == "linear":
        return ClassificationHead(input_dim=input_dim, num_classes=num_classes)
    if head_type == "mlp":
        return MLPClassificationHead(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=mlp_hidden_dim,
            dropout=mlp_dropout,
        )
    if head_type == "cosine":
        return CosineClassificationHead(input_dim=input_dim, num_classes=num_classes, scale=cosine_s)
    if head_type in {"arcface", "cosface"}:
        return MarginClassificationHead(
            input_dim=input_dim,
            num_classes=num_classes,
            margin_type=head_type,
            scale=scale,
            margin=margin,
        )
    if head_type == "subcenter_arcface":
        return SubCenterArcFaceHead(
            input_dim=input_dim,
            num_classes=num_classes,
            subcenters=subcenter_k,
            scale=subcenter_s,
            margin=subcenter_m,
        )
    raise ValueError("head_type must be one of: linear, mlp, cosine, arcface, cosface, subcenter_arcface")


def projector_from_checkpoint(checkpoint: dict) -> ProjectionHead:
    config = ProjectorConfig(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint.get("hidden_dim", 512)),
        output_dim=int(checkpoint.get("output_dim", 256)),
        dropout=float(checkpoint.get("dropout", 0.1)),
    )
    projector = build_projector(config)
    projector.load_state_dict(checkpoint["state_dict"])
    return projector
