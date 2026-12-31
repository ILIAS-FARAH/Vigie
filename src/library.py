"""Bibliothèque locale de Vigie. Seule une sauvegarde explicite conserve le MP4."""
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import UUID

from pydantic import BaseModel, Field, StrictBool, StrictInt

WRITE_LOCK = Lock()


class Review(BaseModel):
    ranges: list[tuple[StrictInt, StrictInt]]
    done: StrictBool


class Reviews(BaseModel):
    closed: Review
    yawn: Review
    nod: Review

    def validate_times(self, seconds: float) -> None:
        for review in (self.closed, self.yawn, self.nod):
            previous = 0
            for start, end in review.ranges:
                if not previous <= start < end <= math.floor(seconds * 1000 + 1e-6):
                    raise ValueError("Intervalles hors vidéo ou superposés.")
                previous = end


class SaveRequest(BaseModel):
    name: str = Field(min_length=1, max_length=512)
    recorded: StrictBool
    revision: StrictInt = Field(ge=0)
    reviews: Reviews


class Entry(SaveRequest):
    id: str
    saved_at: str
    seconds: float = Field(gt=0, allow_inf_nan=False)
    # Transitions du motif uniquement, pour évaluer sans charger les mesures image par image.
    signals: list[tuple[float, int | None, str]]


class Conflict(Exception):
    """La version affichée est antérieure à celle du disque."""


def _read_entry(folder: Path) -> Entry:
    entry = Entry.model_validate_json((folder / "library.json").read_bytes())
    if entry.id != folder.name or UUID(entry.id).hex != entry.id or entry.revision < 1:
        raise ValueError("Identifiant ou révision invalide.")
    entry.reviews.validate_times(entry.seconds)
    return entry


def catalogue(root: Path) -> dict:
    items = []
    skipped = 0
    for folder in root.glob("*"):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        try:
            if not all((folder / name).is_file() for name in ("video.mp4", "session.json")):
                raise ValueError("Session incomplète.")
            items.append(_read_entry(folder))
        except (ValueError, OSError):
            skipped += 1
            logging.warning("Session de bibliothèque illisible : %s", folder.name)
    return {"items": sorted(items, key=lambda e: e.saved_at), "skipped": skipped}


def _write_entry(folder: Path, entry: Entry) -> None:
    tmp = folder / "library.json.tmp"
    try:
        tmp.write_text(entry.model_dump_json(), encoding="utf-8")
        tmp.replace(folder / "library.json")
    finally:
        tmp.unlink(missing_ok=True)


def save_session(root: Path, temporary: Path, identifier: UUID, payload: SaveRequest) -> Entry:
    """Publie les fichiers complets ensemble, puis ne remplace que les annotations."""
    target = root / identifier.hex
    with WRITE_LOCK:
        if target.exists():
            entry = _read_entry(target)
            if entry.revision != payload.revision:
                raise Conflict
            payload.reviews.validate_times(entry.seconds)
            entry.reviews = payload.reviews
            entry.revision += 1
            _write_entry(target, entry)
            return entry

        source = temporary / identifier.hex
        if payload.revision or not (source / "session.json").is_file():
            raise FileNotFoundError
        session = json.loads((source / "session.json").read_bytes())
        if session["id"] != identifier.hex:
            raise ValueError("Session incohérente.")
        payload.reviews.validate_times(session["seconds"])
        signals = []
        for row in session["rows"]:
            state = (row[4], row[6])
            if not signals or signals[-1][1:] != state:
                signals.append((row[0], *state))
        entry = Entry(id=identifier.hex, name=payload.name, recorded=payload.recorded,
                      revision=1, reviews=payload.reviews, seconds=session["seconds"],
                      saved_at=datetime.now(timezone.utc).isoformat(), signals=signals)
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root, prefix=".save-") as staging:
            folder = Path(staging) / identifier.hex
            folder.mkdir()
            for filename in ("video.mp4", "session.json"):
                shutil.copyfile(source / filename, folder / filename)
            _write_entry(folder, entry)
            folder.rename(target)
        return entry
