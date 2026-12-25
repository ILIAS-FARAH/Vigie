"""Sept plis externes CUDA, avec conducteur de validation fixé avant entraînement."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from torch.utils.data import DataLoader

from src.dmd import AUDIT, INTERIM, PROCESSED, check_splits, config, save
from src.eval.calibrate import ROOT, analyze
from src.eval.metrics import breakdown, infer
from src.models.baseline import restore
from src.models.dataset import Images, read_split
from src.models.train import require_cuda, train


def folds(subjects: list[int]) -> list[dict]:
    ids = sorted(subjects)
    if len(ids) != 7 or len(set(ids)) != 7:
        raise ValueError("Sept conducteurs distincts requis")
    result = []
    for i, test in enumerate(ids):
        val = ids[(i+1) % len(ids)]
        groups = dict(test=[test], val=[val], train=[s for s in ids if s not in (test, val)])
        check_splits(groups, set(ids))
        result.append(groups)
    return result


def partition(rows: list[dict], groups: dict) -> dict:
    owners = check_splits(groups, {int(r["subject_id"]) for r in rows})
    seen, output = {}, {name: [] for name in groups}
    for row in rows:
        sid = int(row["subject_id"])
        if seen.setdefault(row["session"], sid) != sid:
            raise ValueError("Session partagée entre conducteurs")
        output[owners[sid]].append(row)
    return output


def verify(path: Path) -> None:
    with ZipFile(path) as z:
        expected = json.loads(z.read("sha256.json"))
        if (not expected or len(z.namelist()) != len(expected)+1 or
                set(z.namelist()) != set(expected) | {"sha256.json"} or
                any(hashlib.sha256(z.read(k)).hexdigest() != v for k, v in expected.items())):
            raise ValueError("Archive incomplète ou empreinte incorrecte")


def run_cv(device: str = "cuda") -> Path:
    require_cuda(device)
    print(f"CUDA : {torch.cuda.get_device_name(0)}", flush=True)
    cfg = config()
    if cfg["sampling"]["fps"] != 3 or cfg["classes"] != ["eyes_state/open", "eyes_state/close"]:
        raise ValueError("Le protocole requiert les recadrages binaires P1 à 3 FPS")
    # Vérifier les entrées du rejeu avant de mobiliser le GPU.
    for p in (AUDIT, INTERIM / "intervals.csv"):
        if not p.is_file():
            raise FileNotFoundError(p)
    rows = [r for split in ("train", "val", "test") for r in read_split(cfg, split)]
    run = ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    save(run / "protocol.json", cfg)
    input_files = [AUDIT, INTERIM / "intervals.csv", PROCESSED / "samples.csv", PROCESSED / "splits.json",
                   *[Path(r["path"]) for r in rows]]
    save(run / "inputs.sha256.json", {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in input_files})
    for groups in folds(cfg["subjects"]):
        print(f"Pli externe : sujet {groups['test'][0]}", flush=True)
        folder = run / f"subject_{groups['test'][0]}"
        sets = partition(rows, groups)
        save(folder / "groups.json", groups)
        train(False, device, fold=(sets["train"], sets["val"], folder, groups))
        model, bundle = restore(folder / "best.pt", device)
        for name in ("val", "test"):
            data = sets[name]
            loader = DataLoader(Images(data, bundle["classes"]), batch_size=cfg["training"]["batch_size"])
            y, probs = infer(model, loader, device)
            save(folder / f"{name}.json", breakdown(data, y, probs, bundle["classes"]))
            with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(out, fieldnames=[*data[0], "p_close", "prediction"])
                writer.writeheader()
                for row, prob in zip(data, probs):
                    writer.writerow({**row, "split": name, "p_close": float(prob[1]),
                                     "prediction": bundle["classes"][int(prob.argmax())]})
        save(folder / "sha256.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in folder.iterdir() if p.is_file()})
    analyze(run)
    archive = run.with_suffix(".zip")
    with ZipFile(archive, "x", ZIP_DEFLATED) as z:
        hashes = {}
        for p in sorted(run.rglob("*")):
            if p.is_file():
                key = p.relative_to(run).as_posix()
                content = p.read_bytes()
                hashes[key] = hashlib.sha256(content).hexdigest()
                z.writestr(key, content)
        z.writestr("sha256.json", json.dumps(hashes, indent=2))
    verify(archive)
    return archive


def prepare() -> None:
    cfg = config()
    rows = [r for split in ("train", "val", "test") for r in read_split(cfg, split)]
    plan = []
    for groups in folds(cfg["subjects"]):
        counts = {k: len(v) for k, v in partition(rows, groups).items()}
        plan.append(dict(subjects=groups, images=counts))
    save(ROOT / "plan.json", dict(status="Protocole préparé, métriques après exécution CUDA",
                                  settings=cfg["cv"], folds=plan))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", type=Path)
    cli.add_argument("--prepare", action="store_true", help="Contrôler les index uniquement")
    args = cli.parse_args()
    if args.verify:
        verify(args.verify)
        print("SHA-256 OK")
    elif args.prepare:
        prepare()
    else:
        print(run_cv())
