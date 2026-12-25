"""Création du dataset binaire par session, sans charger les vidéos en RAM."""
from collections import Counter, defaultdict
import csv
import logging
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.data.parse_annotations import sessions
from src.dmd import INTERIM, LABELS, PROCESSED, REPORTS, check_splits, config, save
from src.vision_dmd import Cropper, sample_video


def targets(classes: list[str]) -> dict[str, dict[int, str]]:
    mapping = yaml.safe_load(LABELS.read_text(encoding="utf-8"))["sessions"]
    by_session: dict[str, dict[int, str]] = defaultdict(dict)
    with (INTERIM / "intervals.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            session, key = row["session"], row["action_id"]
            label = mapping[session][key]
            if label != row["label"]:
                raise ValueError("Incohérence de mapping, recréer intervals.csv")
            if label not in classes:
                continue
            for frame in range(int(row["start_frame"]), int(row["end_frame"]) + 1):
                if frame in by_session[session]:
                    raise ValueError(f"États oculaires concurrents : {session}, {frame}")
                by_session[session][frame] = label
    return by_session


def build() -> None:
    cfg = config()
    options = cfg["sampling"]
    rows = sessions()
    owner = check_splits(cfg["splits"], {r["subject_id"] for r in rows})
    labels = targets(cfg["classes"])
    stats: dict[str, Any] = {"by_session": {}, "by_split": {}, "warnings": []}
    for part, ids in cfg["splits"].items():
        glasses = {r["glasses"] for r in rows if r["subject_id"] in ids}
        if glasses != {True, False}:
            warning = f"{part} : lunettes={sorted(glasses)}, comparaison impossible dans ce split"
            logging.warning(warning)
            stats["warnings"].append(warning)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    index = PROCESSED / "samples.csv"
    tmp = index.with_suffix(".tmp")
    crop = Cropper(options)
    try:
        with tmp.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["subject_id", "session", "glasses", "split", "video_frame",
                             "annotation_frame", "time_s", "label", "path"])
            for row in rows:
                sid, session = row["subject_id"], row["session"]
                part = owner[sid]
                stream = row["videos"]["face_camera"]
                folder = PROCESSED / "frames" / str(sid) / "s5" / session
                folder.mkdir(parents=True, exist_ok=True)
                counts: Counter[str] = Counter()
                if not labels.get(session):
                    raise ValueError(f"Aucune cible : {session}")
                for index_v, frame in sample_video(Path(stream["path"]), stream["fps"], options["fps"]):
                    index_a = index_v + stream["shift"]
                    label = labels[session].get(index_a)
                    if label is None:
                        counts["excluded"] += 1
                        continue
                    image = crop(frame)
                    if image is None:
                        counts["no_face"] += 1
                        counts["missed_" + label] += 1
                        continue
                    path = folder / f"{index_v:06d}.png"
                    if not cv2.imwrite(str(path), image):
                        raise OSError(path)
                    writer.writerow([sid, session, row["glasses"], part, index_v, index_a,
                                     round(index_a / stream["fps"], 6), label, path.as_posix()])
                    counts[label] += 1
                if not sum(counts[c] for c in cfg["classes"]):
                    raise ValueError(f"Aucun échantillon utilisable pour {session}")
                stats["by_session"][session] = counts
                stats["by_split"].setdefault(part, Counter()).update(counts)
                logging.info("%s %s %s", part, session, dict(counts))
    finally:
        crop.close()
    tmp.replace(index)
    save(PROCESSED / "splits.json", dict(**cfg["splits"], sampling=options, classes=cfg["classes"],
                                        sessions={r["session"]: r["subject_id"] for r in rows}))
    save(REPORTS / "dmd_dataset.json", stats)


if __name__ == "__main__":
    build()
