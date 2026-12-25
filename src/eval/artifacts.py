"""Lecture sans extraction du dernier export P2, par conducteur externe."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from src.eval.calibrate import ROOT, select, summary_row
from src.dmd import config, save, PROCESSED

P1 = dict(fps=3, threshold=.50, hold_s=.60, source="P1_PROVISIONAL")


def check_run(z: ZipFile, prefix: str, cfg: dict, fold: dict) -> dict:
    run = json.loads(z.read(prefix + "run.json"))
    params = run["params"]
    if run["config"] != cfg or cfg != config():
        raise ValueError("Version du protocole incompatible")
    if params["device"] != "cuda" or not params["cuda"] or "+cpu" in params["torch_version"]:
        raise ValueError("Version CUDA incohérente")
    inputs = json.loads(z.read("inputs.sha256.json"))
    digest = hashlib.sha256()
    for name in ("splits.json", "samples.csv"):
        p = PROCESSED / name
        data = p.read_bytes()
        if inputs[p.as_posix()] != hashlib.sha256(data).hexdigest():
            raise ValueError("Empreinte des données incompatible")
        digest.update(data)
    if digest.hexdigest() != params["dataset"]:
        raise ValueError("Version du dataset incompatible")
    manifest = json.loads(z.read(prefix+"manifest.json"))["sha256"]
    for name in ("best.pt", "run.json", "history.json"):
        if [v for k, v in manifest.items() if Path(k).name == name] != [
                hashlib.sha256(z.read(prefix+name)).hexdigest()]:
            raise ValueError(f"Empreinte du pli incompatible : {name}")
    if summary_row(fold) not in z.read("summary.md").decode("utf-8").splitlines():
        raise ValueError("summary.md incompatible avec calibration.json")
    return params


@lru_cache(maxsize=4)
def _verified_hashes(path: Path, version: tuple[int, ...]) -> dict[str, str]:
    """Vérifie les entrées une fois par version du fichier dans ce processus."""
    with ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or "sha256.json" not in names:
            raise ValueError("Manifeste absent ou doublon ZIP")
        hashes = json.loads(z.read("sha256.json"))
        if set(hashes) != set(names) - {"sha256.json"}:
            raise ValueError("Manifeste incomplet")
        for name, digest in hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(f"SHA-256 incorrect : {name}")
    return hashes


def load_alerts(root: Path = ROOT, subject: int = 1, *, write_reports: bool = False
                ) -> tuple[dict, bytes | None, dict | None]:
    path = max(root.glob("*.zip"), default=None)
    if path is None:
        return P1.copy(), None, None
    stat = path.stat()
    hashes = _verified_hashes(path.resolve(), (stat.st_dev, stat.st_ino, stat.st_size,
                                              stat.st_mtime_ns, stat.st_ctime_ns))
    with ZipFile(path) as z:
        required = {"summary.md", "calibration.json", "protocol.json"}
        if not required <= hashes.keys() or not z.read("summary.md").decode("utf-8").strip():
            raise ValueError("Rapport Colab incomplet")
        folds = json.loads(z.read("calibration.json"))["folds"]
        cfg = json.loads(z.read("protocol.json"))
        if sorted(f["subject"] for f in folds) != [1, 5, 6, 7, 9, 10, 13]:
            raise ValueError("Plis incomplets")
        fold = next(f for f in folds if f["subject"] == subject)
        prefix = f"subject_{subject}/"
        if not {prefix+"groups.json", prefix+"best.pt"} <= hashes.keys():
            raise ValueError("Checkpoint ou groupes absents")
        groups = json.loads(z.read(prefix+"groups.json"))
        if groups["test"] != [subject] or sorted(sum(groups.values(), [])) != sorted(cfg["subjects"]):
            raise ValueError("Fuite entre groupes")
        try:
            run = check_run(z, prefix, cfg, fold)
            best = select(fold["validation_grid"])
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("Métadonnées Colab incomplètes") from exc
        if best != fold["selected"]:
            raise ValueError("Sélection de validation incohérente")
        params = {k: best[k] for k in ("threshold", "hold_s", "fps")}
        if (params["threshold"] not in cfg["cv"]["thresholds"] or
                params["hold_s"] not in cfg["cv"]["holds_s"] or params["fps"] not in (1, 1.5, 3)
                or not 0 < params["threshold"] < 1 or not 0 < params["hold_s"] <= 1):
            raise ValueError("Calibration invalide")
        if subject == 1 and write_reports:
            comparison(root, path, fold, run, hashes[prefix+"best.pt"])
        if best["long"]["recall"] != 1:
            return dict(P1, source="P1_VALIDATION_FAILED"), None, fold
        return dict(params, source=f"{path.stem}/subject_{subject}"), z.read(prefix+"best.pt"), fold


def comparison(root: Path, path: Path, fold: dict, run: dict, digest: str) -> None:
    a, b = fold["test_reference"], fold["test_calibrated"]
    for row, setting in ((a, P1), (b, fold["selected"])):
        if any(row[k] != setting[k] for k in ("threshold", "hold_s", "fps")):
            raise ValueError("Paramètres de test incohérents")
        long = row["long"]
        if (long["n"] <= 0 or not 0 <= long["hits"] <= long["n"] or
                long["recall"] != long["hits"]/long["n"] or row["false_alerts"] < 0):
            raise ValueError("Métriques incohérentes")
    if a["long"]["n"] != b["long"]["n"]:
        raise ValueError("Épisodes différents")
    selected = fold["selected"]["long"]["recall"] == 1
    metrics = {"Fausses alertes": "false_alerts", "Fausses alertes/h": "false_per_hour",
               "Rappel >= 1 s (%)": "recall_pct"}
    def values(row: dict) -> dict:
        return dict(false_alerts=row["false_alerts"], false_per_hour=row["false_per_hour"],
                    recall_pct=100*row["long"]["recall"])
    before, after = values(a), values(b)
    delta = {k: after[k]-before[k] for k in before}
    choice = "subject_1/best.pt" if selected else "Repli P1 (validation insuffisante)"
    save(root / "subject_1.json", dict(archive=path.name, checkpoint=choice, fold_sha256=digest,
         dataset=run["dataset"], torch=run["torch_version"], cuda=run["cuda"],
         before=before, after=after, delta=delta, validation_selected=fold["selected"]))
    lines = ["# Sujet 1 — rejeu du pli 1", "", f"Décision : {choice}.",
             "Même checkpoint avant et après calibration. Transitions exclues. Taux horaire extrapolé.",
             "", "| Mesure | Référence P1 du pli | Candidat calibré | Écart |", "|---|---:|---:|---:|"]
    for label, k in metrics.items():
        lines.append(f"| {label} | {before[k]:.3f} | {after[k]:.3f} | {delta[k]:+.3f} |")
    (root / "subject_1.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspecte les résultats du pli 1.")
    parser.add_argument("--write-reports", action="store_true", help="Exporte subject_1.md et subject_1.json.")
    settings, _, fold = load_alerts(write_reports=parser.parse_args().write_reports)
    print(settings)
    if fold is None:
        print("Sujet 1 : P1 historique 4 fausses alertes, rappel >= 1 s 100 %. P2 en attente.")
    else:
        for key in ("test_reference", "test_calibrated"):
            row = fold[key]
            print(key, "fausses alertes", row["false_alerts"], "rappel >= 1 s", row["long"]["recall"])
        before, after = fold["test_reference"], fold["test_calibrated"]
        if after["long"]["recall"] is not None and before["long"]["recall"] is not None:
            print("Écart fausses alertes", after["false_alerts"] - before["false_alerts"],
                  "rappel (points)", round(100*(after["long"]["recall"] - before["long"]["recall"]), 2))
