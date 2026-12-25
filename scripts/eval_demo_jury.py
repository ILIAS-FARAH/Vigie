"""Évalue les alertes archivées à partir des annotations humaines."""

import argparse
import csv
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path


def read_episodes(path, durations):
    episodes = {name: [] for name in durations}
    empty_videos = set()
    pending = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        required = {"video", "start_s", "end_s", "label", "duration_s", "ge_1s", "annotator_status"}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError("Colonnes d’annotation manquantes")
        for line, row in enumerate(rows, 2):
            try:
                name, status = row["video"], row["annotator_status"]
                if name not in durations or status not in {"todo", "done"}:
                    raise ValueError("Vidéo inconnue ou statut invalide")
                if status == "todo":
                    pending.add(name)
                    continue
                if row["label"] == "none":
                    if name in empty_videos or any(row[key] for key in ("start_s", "end_s", "duration_s", "ge_1s")):
                        raise ValueError("Une ligne none unique requiert des champs temporels vides")
                    empty_videos.add(name)
                    continue
                if row["label"] != "closed":
                    raise ValueError("Le label doit être closed ou none")
                start, end, duration = (Decimal(row[key]) for key in ("start_s", "end_s", "duration_s"))
                if not all(value.is_finite() for value in (start, end, duration)):
                    raise ValueError("Valeurs temporelles non finies")
                if not 0 <= start < end <= durations[name] or duration != end - start:
                    raise ValueError("Bornes invalides ou durée incohérente")
                if row["ge_1s"] != str(int(duration >= 1)):
                    raise ValueError("ge_1s doit valoir 1 pour une durée ≥ 1 s, sinon 0")
                episodes[name].append((start, end))
            except (InvalidOperation, TypeError, ValueError) as exc:
                raise ValueError(f"Ligne {line} du CSV. {exc}") from exc
    for name, ranges in episodes.items():
        ranges.sort()
        if name in empty_videos and ranges:
            raise ValueError(f"Labels none et closed incompatibles pour {name}")
        if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
            raise ValueError(f"Intervalles superposés pour {name}")
        if not ranges and name not in empty_videos:
            pending.add(name)
    return episodes, sorted(pending)


def evaluate(path, archive):
    runs = json.loads(archive.read_text(encoding="utf-8"), parse_float=Decimal)["results"]
    durations = {run["video"]: run["seconds"] for run in runs}
    episodes, pending = read_episodes(path, durations)
    if pending:
        return {"statut": "indéterminé", "videos_a_completer": pending,
                "rappel_ge_1s": None, "fausses_alertes_par_heure": None}
    results = []
    for run in runs:
        name = run["video"]
        ranges = episodes[name]
        matched = set()
        for alert in run["alerts"]:
            for index, (start, end) in enumerate(ranges):
                if index not in matched and start <= alert["start_s"] < end:
                    matched.add(index)
                    break
        long_episodes = {i for i, (start, end) in enumerate(ranges) if end - start >= 1}
        detected = len(long_episodes & matched)
        false_alerts = len(run["alerts"]) - len(matched)
        results.append({
            "video": name, "seuil": float(run["threshold"]),
            "fermetures_ge_1s": len(long_episodes), "detectees_ge_1s": detected,
            "rappel_ge_1s": detected / len(long_episodes) if long_episodes else None,
            "fausses_alertes": false_alerts,
            "fausses_alertes_par_heure": float(false_alerts * 3600 / durations[name]),
        })
    return {"statut": "calculé", "resultats": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/demo_jury/annotations.csv"))
    parser.add_argument("--archive", type=Path, default=Path("reports/dmd_cv/demo_videos_brutes.json"))
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.annotations, args.archive), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
