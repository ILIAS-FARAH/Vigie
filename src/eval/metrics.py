"""Métriques binaires dans l'ordre des classes du checkpoint."""
from typing import Any

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
import torch
from torch.utils.data import DataLoader

from src.models.dataset import Row


@torch.inference_mode()
def infer(model: torch.nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y, probs = [], []
    for images, labels in loader:
        probs.append(model(images.to(device)).softmax(1).cpu().numpy())
        y.append(labels.numpy())
    return np.concatenate(y), np.concatenate(probs)


def scores(y: np.ndarray, probabilities: np.ndarray, names: list[str]) -> dict[str, Any]:
    pred = probabilities.argmax(1)
    labels = list(range(len(names)))
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    both = bool(n.min() > 0)
    return dict(samples=len(y), errors=int((y != pred).sum()), f1_macro=float(f.mean()) if both else None,
                confusion=confusion_matrix(y, pred, labels=labels).tolist(),
                roc_auc=float(roc_auc_score(y, probabilities[:, 1])) if both else None,
                average_precision=float(average_precision_score(y, probabilities[:, 1])) if both else None,
                per_class={name: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]),
                                      support=int(n[i])) for i, name in enumerate(names)})


def breakdown(rows: list[Row], y: np.ndarray, probs: np.ndarray, names: list[str]) -> dict[str, Any]:
    result = {"overall": scores(y, probs, names)}
    for key in ("subject_id", "glasses"):
        values = np.array([r[key] for r in rows])
        groups = ("True", "False") if key == "glasses" else sorted(set(values))
        result[key] = {}
        for value in groups:
            mask = values == value
            result[key][str(value)] = scores(y[mask], probs[mask], names) if mask.any() else None
    return result
