"""Intervalles inclusifs, avec identifiants locaux à une session OpenLABEL."""
import csv
import logging
from pathlib import Path
from itertools import groupby
from typing import Iterator

import yaml

from src.dmd import AUDIT, INTERIM, LABELS, config, load
from src.data.audit_dmd import Record, validate


def contiguous(indices: list[int]) -> Iterator[tuple[int, int]]:
    for _, group in groupby(enumerate(sorted(set(indices))), lambda pair: pair[1] - pair[0]):
        values = [value for _, value in group]
        yield values[0], values[-1]


def sessions() -> list[Record]:
    report = load(AUDIT)
    rows = report["sessions"]
    if not rows or report["errors"] or any(r["errors"] for r in rows):
        raise ValueError("Corriger les erreurs dans reports/dmd_audit.md avant de poursuivre")
    return rows


def parse() -> None:
    config()
    rows = sessions()
    mapping = {r["session"]: r["actions"] for r in rows}
    INTERIM.mkdir(parents=True, exist_ok=True)
    with (INTERIM / "intervals.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["subject_id", "session", "action_id", "label", "start_frame", "end_frame",
                         "start_s", "end_s_exclusive", "glasses"])
        count = 0
        for row in rows:
            doc = load(Path(row["annotation"]))["openlabel"]
            sid, session = row["subject_id"], row["session"]
            if validate(doc, sid)["actions"] != mapping[session]:
                raise ValueError("Actions modifiées, refaire l'audit")
            fps = row["videos"]["face_camera"]["fps"]
            for key, label in mapping[session].items():
                frames = [int(i) for i, f in doc["frames"].items() if key in f.get("actions", {})]
                for first, last in contiguous(frames):
                    writer.writerow([sid, session, key, label, first, last, round(first/fps, 6),
                                     round((last+1)/fps, 6), row["glasses"]])
                    count += 1
    LABELS.write_text(yaml.safe_dump({"sessions": mapping}, sort_keys=False, allow_unicode=True),
                      encoding="utf-8")
    logging.info("%d intervalles, %d sessions", count, len(rows))


if __name__ == "__main__":
    parse()
