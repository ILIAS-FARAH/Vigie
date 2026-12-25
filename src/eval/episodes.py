"""Rejeu hors ligne de la baseline binaire sur la grille vidéo native."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from src.dmd import AUDIT, INTERIM, PROCESSED, REPORTS, load, save

OPEN, CLOSED = "eyes_state/open", "eyes_state/close"
BASE = REPORTS / "dmd_baseline"
OUT = REPORTS / "dmd_episodes"
HOLD = 0.60
MAX_GAP = 0.35


class ClosureTimer:
    """Un déclenchement par fermeture continue, au premier échantillon admissible."""
    def __init__(self, hold: float = HOLD, max_gap: float = MAX_GAP):
        if hold < 0:
            raise ValueError("Temporisation négative")
        self.hold = hold
        self.max_gap = max_gap
        self.previous: float | None = None
        self.start: float | None = None
        self.status = "UNKNOWN"

    def update(self, t: float, label: str | None) -> str:
        if self.previous is not None:
            if t <= self.previous:
                raise ValueError("Horodatages non croissants")
            if t - self.previous > self.max_gap:
                self.start = None
        self.previous = t
        if label != CLOSED:
            self.start = None
            self.status = {OPEN: "OPEN", "TRACKING_LOST": "TRACKING_LOST"}.get(label, "UNKNOWN")
        elif self.start is None:
            self.start = t
            self.status = "ALERT" if self.hold == 0 else "PENDING"
        elif self.status in ("ALERT", "ACTIVE"):
            self.status = "ACTIVE"
        elif t - self.start >= self.hold:
            self.status = "ALERT"
        return self.status


def score_session(events: list[tuple[int, int]], samples: list[tuple[int, str | None]],
                  fps: float, hold: float = HOLD, max_gap: float = MAX_GAP) -> dict[str, Any]:
    """Bornes inclusives. Une alerte est appariée une fois, à son déclenchement."""
    timer = ClosureTimer(hold, max_gap)
    episodes = [dict(first=a, last=b, duration_s=(b-a+1)/fps, covered=False, delay_s=None)
                for a, b in events]
    false, alerts = [], []
    for frame, label in samples:
        t = frame / fps
        state = timer.update(t, label)
        event = next((e for e in episodes if e["first"] <= frame <= e["last"]), None)
        if event is not None:
            event["covered"] = True
        if state == "ALERT":
            alerts.append(t)
            if event is None or event["delay_s"] is not None:
                false.append(t)
            else:
                event["delay_s"] = (frame - event["first"]) / fps
    return dict(episodes=episodes, alerts_s=alerts, unmatched_s=false)


def summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    delays = [e["delay_s"] for e in events if e["delay_s"] is not None]
    n = len(events)
    covered = sum(e["covered"] for e in events)
    return dict(n=n, covered=covered, coverage=covered/n if n else None, hits=len(delays),
                recall=len(delays)/n if n else None,
                p95_s=float(np.percentile(delays, 95)) if delays else None)


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row: dict[str, str]) -> tuple[str, int]:
    return row["session"], int(row["video_frame"])


def replay() -> dict[str, Any]:
    run = load(BASE / "run.json")
    cfg = run["config"]
    test = load(BASE / "test.json")
    digest = hashlib.sha256()
    for name in ("splits.json", "samples.csv"):
        digest.update((PROCESSED / name).read_bytes())
    if (digest.hexdigest() != run["params"]["dataset"] or test["labels"] != [OPEN, CLOSED]
            or cfg["sampling"]["fps"] != 3):
        raise ValueError("Index, classes ou cadence incompatibles avec la baseline")
    rows = [r for r in read(PROCESSED / "samples.csv") if r["split"] == "test"]
    truth = {key(r): r["label"] for r in rows}
    errors = sorted(read(BASE / "errors.csv"), key=key)
    predictions = truth.copy()
    groups = []
    for r in errors:
        k = key(r)
        if predictions.get(k) != r["label"] or r["prediction"] not in (OPEN, CLOSED) or r["prediction"] == r["label"]:
            raise ValueError(f"Erreur incohérente ou dupliquée : {k}")
        predictions[k] = r["prediction"]
        t = float(r["time_s"])
        if not groups or groups[-1]["session"] != k[0] or t - groups[-1]["end_s"] > MAX_GAP:
            groups.append(dict(session=k[0], subject=r["subject_id"], start_s=t, frames=[]))
        groups[-1]["end_s"] = t
        groups[-1]["frames"].append(k[1])
    counts = Counter((truth[k], v) for k, v in predictions.items())
    matrix = [[counts[a, b] for b in (OPEN, CLOSED)] for a in (OPEN, CLOSED)]
    if len(truth) != len(rows) or matrix != test["overall"]["confusion"]:
        raise ValueError("Matrice de confusion incompatible")
    intervals = read(INTERIM / "intervals.csv")
    sessions = {}
    checked = set()
    events = []
    for record in load(AUDIT)["sessions"]:
        if record["subject_id"] not in cfg["splits"]["test"]:
            continue
        sid = record["session"]
        stream = record["videos"]["face_camera"]
        fps, length, shift = stream["fps"], stream["frames"], stream["shift"]
        closed, states = [], {}
        for r in intervals:
            if r["session"] != sid or r["label"] not in (OPEN, CLOSED):
                continue
            a, b = int(r["start_frame"])-shift, int(r["end_frame"])-shift
            if r["label"] == CLOSED:
                closed.append((a, b))
            for i in range(a, b+1):
                if i in states:
                    raise ValueError(f"Conflit d'annotations {sid} {i}")
                states[i] = r["label"]
        samples = []
        while (i := round(len(samples)*fps/3)) < length:
            k = sid, i
            if k in truth:
                if truth[k] != states.get(i):
                    raise ValueError(f"Annotation incohérente {k}")
                checked.add(k)
                label = predictions[k]
            else:
                label = "TRACKING_LOST" if i in states else None
            samples.append((i, label))
        result = score_session(closed, samples, fps)
        result.update(seconds=length/fps, unknown=sum(x is None for _, x in samples),
                      lost_s=[i/fps for i, x in samples if x == "TRACKING_LOST"])
        sessions[sid] = result
        events.extend(result["episodes"])
        for group in groups:
            if group["session"] == sid:
                group["alerts_s"] = [t for t in result["alerts_s"] if round(t*fps) in group["frames"]]
    if checked != set(truth) or len(events) != 63 or len(groups) != 15:
        raise ValueError("Le jeu historique P1 a changé")
    seconds = sum(r["seconds"] for r in sessions.values())
    false = sum(len(r["unmatched_s"]) for r in sessions.values())
    bins = {"< 0.35": (0, .35), "0.35 - < 1": (.35, 1), ">= 1": (1, float("inf"))}
    return dict(epoch=test["epoch"], dataset=digest.hexdigest(), fps=3, hold_s=HOLD, gap_s=MAX_GAP,
                seconds=seconds, false_alerts=false, false_per_hour=false*3600/seconds,
                overall=summarize(events), by_duration={
                    name: summarize([e for e in events if lo <= e["duration_s"] < hi])
                    for name, (lo, hi) in bins.items()}, sessions=sessions, error_sequences=groups)


def main() -> None:
    report = replay()
    save(OUT / "summary.json", report)
    lines = ["# DMD — Rejeu historique des fermetures", "",
             "Grille à 3 FPS. Alerte après 0,60 s de fermeture continue, une fois par série.",
             "Toute ouverture, perte de suivi, transition inconnue ou interruption > 0,35 s réinitialise le compteur.",
             "Les prédictions sont reconstituées avec samples.csv et errors.csv. Les annotations servent à "
             "identifier les transitions exclues. Les images stables absentes sont assimilées à TRACKING_LOST.",
             "Ce rejeu partiel dépend des annotations. Les alertes en vidéo continue restent à mesurer.", "",
             "| Durée (s) | Épisodes | Couverts | Détectés | Rappel | Délai p95 (s) |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, row in {"Total": report["overall"], **report["by_duration"]}.items():
        delay = "N/A" if row["p95_s"] is None else f"{row['p95_s']:.3f}"
        lines.append(f"| {name} | {row['n']} | {row['covered']} | {row['hits']} | {row['recall']:.1%} | {delay} |")
    lines += ["", f"{report['false_alerts']} déclenchements non appariés sur {report['seconds']:.2f} s "
              f"de vidéos, soit {report['false_per_hour']:.2f} par heure extrapolée.",
              "Appariement unique au début d’alerte dans un intervalle annoté inclusif. "
              "Le délai va du début annoté au déclenchement, sur les seuls épisodes détectés.", "",
              "## Séquences d’erreurs regroupées par écarts ≤ 0,35 s", "",
              "| Sujet | Début (s) | Fin (s) | Erreurs | Déclenchements (s) |", "|---|---:|---:|---:|---|"]
    for g in report["error_sequences"]:
        alerts = ", ".join(f"{t:.3f}" for t in g["alerts_s"]) or "—"
        lines.append(f"| {g['subject']} | {g['start_s']:.3f} | {g['end_s']:.3f} | {len(g['frames'])} | {alerts} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
