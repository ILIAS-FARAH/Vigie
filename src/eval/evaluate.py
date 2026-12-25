"""Évaluation hors sujet et exemples d'erreurs localisables dans les sources."""
import argparse
import csv
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve
import torch
from torch.utils.data import DataLoader

from src.dmd import REPORTS, config, load, save
from src.eval.metrics import breakdown, infer
from src.models.baseline import restore
from src.models.dataset import Images, Row, fingerprint, read_split


def error_report(folder: Path, scores: dict[str, Any], bundle: dict[str, Any]) -> None:
    """FP et FN définis par rapport à la seconde classe (yeux fermés par défaut)."""
    def fmt(x: float | None) -> str:
        return "N/A" if x is None else f"{x:.3f}"

    positive = bundle["classes"][1]
    lines = [f"# DMD · {bundle['params']['mode']} · époque {bundle['epoch']}", "",
             f"Classe positive : `{positive}`. Les scores portent sur les recadrages exploitables.",
             "Les images proches d'un même conducteur sont corrélées.", "",
             "| Groupe | Images | Positives | FP | FN | Précision + | Rappel + | F1 macro |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    groups = {"Test": scores["overall"]}
    for key, title in (("subject_id", "Sujet"), ("glasses", "Lunettes")):
        groups.update({f"{title} {k}": v for k, v in scores[key].items()})
    for key, values in groups.items():
        if values is None:
            lines.append(f"| {key} | 0 | — | — | — | — | — | N/A |")
            continue
        (_, fp), (fn, _) = values["confusion"]
        pos = values["per_class"][positive]
        lines.append(f"| {key} | {values['samples']} | {pos['support']} | {fp} | {fn} | "
                     f"{fmt(pos['precision'])} | {fmt(pos['recall'])} | {fmt(values['f1_macro'])} |")
    lines.extend(["", "FP = fermeture prédite sur des yeux ouverts. FN = fermeture manquée.",
                  "Une précision sans prédiction positive vaut zéro par convention.",
                  "Voir `errors.csv` pour retrouver chaque erreur par session et horodatage.",
                  "Les groupes lunettes et conducteur se confondent si chaque groupe ne contient "
                  "qu'une personne. Aucune conclusion causale sur les lunettes n'est possible.",
                  "Ce classifieur image par image ne mesure pas la somnolence temporelle."])
    (folder / "errors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def charts(folder: Path, rows: list[Row], y: np.ndarray, probs: np.ndarray,
           metrics: dict[str, Any], names: list[str], epoch: int) -> None:
    short = [c.split("/")[-1] for c in names]
    groups = [("Test", metrics["overall"], np.ones(len(y), dtype=bool))]
    for key, title in (("subject_id", "Sujet"), ("glasses", "Lunettes")):
        for value, result in metrics[key].items():
            if result is not None:
                mask = np.array([r[key] == value for r in rows])
                groups.append((f"{title} {value}", result, mask))
    fig, axes = plt.subplots(len(groups), 3, figsize=(11, 3.35*len(groups)), squeeze=False,
                             constrained_layout=True)
    for (title, result, mask), (matrix, roc, pr) in zip(groups, axes):
        ConfusionMatrixDisplay(np.array(result["confusion"]), display_labels=short).plot(
            ax=matrix, cmap="Blues", colorbar=False, values_format="d")
        matrix.set(title=f"{title} · n={mask.sum()}", xlabel="Prédit", ylabel="Annoté")
        if result["roc_auc"] is None:
            for ax in (roc, pr):
                ax.set_title("N/A · une seule classe")
            continue
        truth, positive = y[mask], probs[mask, 1]
        fpr, tpr, _ = roc_curve(truth, positive)
        prec, rec, _ = precision_recall_curve(truth, positive)
        roc.plot(fpr, tpr, color="#176896")
        roc.plot([0, 1], [0, 1], "--", color="gray")
        roc.set(title=f"ROC · AUC {result['roc_auc']:.3f}", xlabel="Taux de faux positifs",
                ylabel="Rappel", xlim=(0, 1), ylim=(0, 1.02))
        pr.step(rec, prec, where="post", color="#007863")
        pr.axhline(truth.mean(), ls="--", color="gray")
        pr.set(title=f"Précision-rappel · AP {result['average_precision']:.3f}",
               xlabel="Rappel", ylabel="Précision", xlim=(0, 1), ylim=(0, 1.02))
    fig.suptitle(f"DMD s5 · {folder.name} · classe positive = {short[1]} · époque {epoch}", fontsize=15)
    fig.savefig(folder / "test.png", dpi=120)
    plt.close(fig)
    history = load(folder / "history.json")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
    for ax, label, values in zip(axes, ["Perte pondérée · train", "F1-macro · validation"],
                                [[r["train_loss"] for r in history],
                                 [r["validation"]["overall"]["f1_macro"] for r in history]]):
        ax.plot([r["epoch"] for r in history], values, marker="o")
        ax.axvline(epoch, color="gray", ls="--", label="Époque retenue")
        ax.set(xlabel="Époque", title=label)
        ax.legend()
    fig.savefig(folder / "learning.png", dpi=120)
    plt.close(fig)


def evaluate(mode: str, device: str) -> None:
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Évaluation complète réservée au GPU CUDA.")
    cfg = config()
    torch.set_num_threads(cfg["training"]["cpu_threads"])
    folder = REPORTS / f"dmd_{mode}"
    model, bundle = restore(Path("models/dmd") / f"{mode}.pt", device)
    if (bundle["params"]["dataset"] != fingerprint() or bundle["splits"] != cfg["splits"]
            or bundle["params"] != load(folder / "run.json")["params"]):
        raise ValueError("Checkpoint et dataset/expérience incompatibles")
    rows = read_split(cfg, "test")
    names = bundle["classes"]
    loader = DataLoader(Images(rows, names), batch_size=cfg["training"]["batch_size"], shuffle=False)
    y, probs = infer(model, loader, device)
    scores = breakdown(rows, y, probs, names)
    save(folder / "test.json", dict(mode=mode, epoch=bundle["epoch"], labels=names, **scores))
    with (folder / "errors.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=[*rows[0], "prediction", "p_positive"])
        writer.writeheader()
        for row, actual, prob in zip(rows, y, probs):
            pred = int(prob.argmax())
            if pred != actual:
                writer.writerow(dict(**row, prediction=names[pred], p_positive=float(prob[1])))
    error_report(folder, scores, bundle)
    charts(folder, rows, y, probs, scores, names, bundle["epoch"])
    logging.info("Test %s : %s", mode, scores["overall"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--device", choices=("cuda",), default="cuda")
    args = cli.parse_args()
    evaluate("smoke_cuda" if args.smoke else "baseline_cuda", args.device)
