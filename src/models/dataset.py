"""Index léger des images, contrôles de provenance à chaque chargement."""
import csv
import hashlib
from pathlib import Path
import random
from typing import Any

import cv2
from torch import Tensor
from torch.utils.data import Dataset

from src.dmd import PROCESSED, check_splits, load
from src.models.baseline import tensor

Row = dict[str, str]


def fingerprint() -> str:
    digest = hashlib.sha256()
    for name in ("splits.json", "samples.csv"):
        digest.update((PROCESSED / name).read_bytes())
    return digest.hexdigest()


def read_split(cfg: dict[str, Any], split: str, limit: int = 0) -> list[Row]:
    info = load(PROCESSED / "splits.json")
    owners = check_splits(cfg["splits"], set(cfg["subjects"]))
    for key, value in {**cfg["splits"], "sampling": cfg["sampling"], "classes": cfg["classes"]}.items():
        if info[key] != value:
            raise ValueError("Configuration différente du dataset, relancer build_dataset")
    rows: list[Row] = []
    with (PROCESSED / "samples.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            sid = int(row["subject_id"])
            folder = PROCESSED / "frames" / str(sid) / "s5" / row["session"]
            if (owners[sid] != row["split"] or info["sessions"][row["session"]] != sid
                    or Path(row["path"]).parent != folder or row["label"] not in info["classes"]):
                raise ValueError(f"Incohérence de split : {row}")
            if row["split"] == split:
                rows.append(row)
    if {int(r["subject_id"]) for r in rows} != set(info[split]):
        raise ValueError(f"Sujet absent du split {split}")
    if limit:
        rng = random.Random(cfg["seed"])
        kept = []
        for sid in info[split]:
            group = [r for r in rows if int(r["subject_id"]) == sid]
            kept.extend(rng.sample(group, min(len(group), limit)))
        rows = kept
    return rows


class Images(Dataset):
    def __init__(self, rows: list[Row], classes: list[str]):
        self.rows = rows
        self.classes = classes

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[Tensor, int]:
        row = self.rows[i]
        gray = cv2.imread(row["path"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(row["path"])
        return tensor(gray), self.classes.index(row["label"])
