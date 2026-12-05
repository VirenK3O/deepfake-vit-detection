"""Backbones loaded through timm: XceptionNet (baseline), DeiT-Small (+ linear probe), MobileViT-S."""
import timm
import torch.nn as nn

from .common import MODEL_NAMES


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model {name}; choose from {list(MODEL_NAMES)}")
    model = timm.create_model(MODEL_NAMES[name], pretrained=pretrained, num_classes=1)
    if name.endswith("_linear"):                       
        head = {id(p) for p in model.get_classifier().parameters()}
        for p in model.parameters():
            p.requires_grad = id(p) in head
    return model


class Logit(nn.Module):
    """Wrap a model so forward() returns a (B,) logit."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x).squeeze(-1)
