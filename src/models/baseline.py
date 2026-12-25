"""Petit CNN pour les deux états stables des yeux."""
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def tensor(gray: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(gray).unsqueeze(0).float().div(127.5).sub(1)


class SpatialPool(nn.Module):
    """Même grille 3×6, sans backward CUDA non déterministe du pooling adaptatif."""

    @staticmethod
    def grid(x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        cells = [x[..., i*h//3:((i+1)*h+2)//3, j*w//6:((j+1)*w+5)//6].mean((-2, -1))
                 for i in range(3) for j in range(6)]
        return torch.stack(cells, dim=-1).unflatten(-1, (3, 6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            return self.grid(x)
        return nn.functional.adaptive_avg_pool2d(x, (3, 6))


def network(classes: int) -> nn.Module:
    layers = []
    channels = 1
    for width in (16, 32, 48):
        layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
        channels = width
    return nn.Sequential(*layers, SpatialPool(), nn.Flatten(),
                         nn.Dropout(0.2), nn.Linear(channels*18, classes))


def restore(path: Path, device: str) -> tuple[nn.Module, dict[str, Any]]:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    model = network(len(bundle["classes"]))
    model.load_state_dict(bundle["state"])
    return model.to(device).eval(), bundle
