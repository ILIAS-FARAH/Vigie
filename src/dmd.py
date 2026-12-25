"""Paramètres partagés. Toutes les commandes démarrent à la racine du projet."""
import json
import logging
from pathlib import Path
from typing import Any

import yaml

RAW = Path("data/raw/dmd_extract")
INTERIM = Path("data/interim")
PROCESSED = Path("data/processed")
REPORTS = Path("reports")
LABELS = Path("configs/labels.yaml")
CONFIG = Path("configs/pipeline.yaml")
AUDIT = REPORTS / "dmd_audit.json"


def config() -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_splits(splits: dict[str, list[int]], subjects: set[int]) -> dict[int, str]:
    if set(splits) != {"train", "val", "test"} or not all(splits.values()):
        raise ValueError("Trois splits non vides obligatoires")
    groups = [(s, part) for part, members in splits.items() for s in members]
    if len(groups) != len(subjects) or set(dict(groups)) != subjects:
        raise ValueError("Fuite ou sujet manquant : chaque sujet doit appartenir à un seul split")
    return dict(groups)


def save(path: Path, data: Any) -> None:
    if path.is_absolute() or ".." in path.parts or path.is_relative_to("data/raw"):
        raise ValueError(f"Destination interdite : {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
