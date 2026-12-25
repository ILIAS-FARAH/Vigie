"""Entraînement train/val uniquement. Le test est réservé à src.eval.evaluate."""
import argparse
import hashlib
from collections import Counter
import logging
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dmd import REPORTS, config, save
from src.eval.metrics import breakdown, infer
from src.models.baseline import network
from src.models.dataset import Images, fingerprint, read_split


def track(path: Path, history: list[dict[str, Any]], params: dict[str, Any]) -> None:
    """Backend MLflow local. Les journaux JSON sont toujours disponibles."""
    try:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow
        mlflow.set_tracking_uri("sqlite:///reports/dmd_mlflow.db")
        mlflow.set_experiment("dmd_eyes")
        with mlflow.start_run(run_name=path.name):
            mlflow.log_params(params)
            for row in history:
                metrics = row["validation"]["overall"]
                mlflow.log_metrics({"train_loss": row["train_loss"], "val_f1_macro": metrics["f1_macro"]},
                                   step=row["epoch"])
    except Exception as exc:
        logging.warning("MLflow indisponible (%s), suivi JSON dans %s", exc, path)


def require_cuda(device: str) -> None:
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Entraînement réservé au GPU CUDA. Vérifier PyTorch CUDA et le pilote NVIDIA.")


def train(smoke: bool, device: str, epochs: int | None = None, *,
          fold: tuple[list, list, Path, dict] | None = None) -> None:
    require_cuda(device)
    cfg = config()
    hp = cfg["training"]
    seed = cfg["seed"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(hp["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    names = cfg["classes"]
    if len(names) != 2 or len(set(names)) != 2:
        raise ValueError("Deux états distincts requis")
    limit = hp["smoke_per_subject"] if smoke else 0
    if fold is None:
        tr = read_split(cfg, "train", limit)
        val = read_split(cfg, "val", limit)
    else:
        tr, val, fold_folder, groups = fold
    counts = Counter(r["label"] for r in tr)
    if len(counts) != 2 or len({r["label"] for r in val}) != 2:
        raise ValueError("Les deux classes sont nécessaires dans train et val")
    batch = hp["batch_size"]
    loader = DataLoader(Images(tr, names), batch_size=batch, shuffle=True, num_workers=0)
    valid = DataLoader(Images(val, names), batch_size=batch, shuffle=False, num_workers=0)
    model = network(len(names)).to(device)
    weights = torch.tensor([len(tr)/(2*counts[c]) for c in names], device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"])
    steps = epochs if epochs is not None else hp["smoke_epochs" if smoke else "epochs"]
    if steps < 1:
        raise ValueError("Nombre d'époques incorrect")
    mode = "smoke_cuda" if smoke else "baseline_cuda"
    folder = REPORTS / f"dmd_{mode}"
    weights_path = Path("models/dmd") / f"{mode}.pt"
    if fold is not None:
        folder, mode = fold_folder, "cv"
        weights_path = folder / "best.pt"
    weights_path.parent.mkdir(exist_ok=True, parents=True)
    params = dict(mode=mode, seed=seed, device=device, epochs=steps, batch=batch, lr=hp["lr"],
                  torch_version=str(torch.__version__), dataset=fingerprint(),
                  gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                  train_size=len(tr), val_size=len(val), train_counts=dict(counts))
    save(folder / "run.json", dict(params=params, config=cfg))
    logging.info("%s", params)
    best = -1.0
    history = []
    for epoch in range(1, steps + 1):
        model.train()
        loss_sum = total_weight = 0.
        for x, y in loader:
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device)), y)
            loss.backward()
            opt.step()
            weight = float(weights[y].sum())
            loss_sum += loss.item() * weight
            total_weight += weight
        truth, probs = infer(model, valid, device)
        metrics = breakdown(val, truth, probs, names)
        score = metrics["overall"]["f1_macro"]
        history.append(dict(epoch=epoch, train_loss=loss_sum/total_weight, validation=metrics))
        save(folder / "history.json", history)
        if fold is None:
            logging.info("Époque %d/%d, F1-macro val %.4f", epoch, steps, score)
        if score > best:
            best = score
            torch.save(dict(state=model.state_dict(), epoch=epoch, classes=names, params=params,
                            sampling=cfg["sampling"], splits=cfg["splits"] if fold is None else groups), weights_path)
    save(folder / "manifest.json", {
        "best_val_f1_macro": best,
        "sha256": {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (weights_path, folder / "run.json", folder / "history.json",
                             Path("configs/pipeline.yaml"), Path("src/models/train.py"))}
    })
    if hp["mlflow"] and fold is None:
        track(folder, history, params)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--device", choices=("cuda",), default="cuda")
    cli.add_argument("--epochs", type=int)
    args = cli.parse_args()
    train(args.smoke, args.device, args.epochs)
