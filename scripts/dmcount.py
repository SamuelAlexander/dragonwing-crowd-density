"""DM-Count crowd-density model, as an export-friendly PyTorch module.

The network is DM-Count (Wang, Liu, Samaras, Nguyen, "Distribution Matching for Crowd
Counting", NeurIPS 2020), https://github.com/cvlab-stonybrook/DM-Count .
The layers below copy its `models.py` so the original checkpoints load unchanged:
Copyright (c) 2020 CVLab@StonyBrook, MIT license, full text in licenses/DM-Count-MIT.txt.

Two changes for deployment, neither alters the math:
- ImageNet normalization moves inside the model, so the input is RGB in [0, 1], the way
  IMSDK's `qtimlvconverter` and AI Hub's zoo models feed images.
- Only the density map is returned (the original also returns a normalized copy). Its
  sum is the people count; each output cell covers 8x8 input pixels.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

VGG19_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M",
             512, 512, 512, 512, "M", 512, 512, 512, 512]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
STRIDE = 8


def _features() -> nn.Sequential:
    layers: list[nn.Module] = []
    c_in = 3
    for v in VGG19_CFG:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            layers += [nn.Conv2d(c_in, v, kernel_size=3, padding=1), nn.ReLU(inplace=True)]
            c_in = v
    return nn.Sequential(*layers)


class DMCount(nn.Module):
    """Input: 1x3xHxW RGB in [0, 1] (H and W multiples of 16). Output: 1x1x(H/8)x(W/8)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = _features()
        self.reg_layer = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        )
        self.density_layer = nn.Sequential(nn.Conv2d(128, 1, 1), nn.ReLU())
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.mean) / self.std
        x = self.features(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        x = self.reg_layer(x)
        return self.density_layer(x)


def load(checkpoint: str) -> DMCount:
    """Load an original DM-Count checkpoint (.pth state dict) into DMCount."""
    model = DMCount()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) - {"mean", "std"} or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    return model.eval()
