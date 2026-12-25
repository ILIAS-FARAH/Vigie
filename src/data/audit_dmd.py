"""Contrôle OpenLABEL et vidéos DMD sans écriture dans les sources."""
import argparse
from collections import defaultdict
import json
import logging
import math
from pathlib import Path
from typing import Any

import cv2

from src.dmd import AUDIT, RAW, REPORTS, config, load, save

Record = dict[str, Any]


def intervals(items: list[Record]) -> set[int]:
    result: set[int] = set()
    for item in items:
        a, b = item["frame_start"], item["frame_end"]
        if type(a) is not int or type(b) is not int or not 0 <= a <= b < 10_000_000:
            raise ValueError(f"Intervalle non valide : {item}")
        if any(i in result for i in range(a, b + 1)):
            raise ValueError(f"Chevauchement : {item}")
        result.update(range(a, b + 1))
    return result


def validate(doc: Record, subject: int) -> Record:
    schema = doc["metadata"]["schema_version"]
    if schema != "1.0.0":
        raise ValueError(f"Version OpenLABEL {schema}")
    driver, = [o for o in doc["objects"].values() if o["type"] == "driver"]
    if int(driver["name"]) != subject:
        raise ValueError("Conducteur différent du dossier")
    meta = {x["name"]: x["val"] for group in driver["object_data"].values() for x in group}
    if (type(meta.get("glasses")) is not bool or not isinstance(meta.get("age"), (float, int))
            or not meta.get("gender")):
        raise ValueError("Métadonnées conducteur manquantes ou invalides")
    domain = intervals(doc["frame_intervals"])
    if not domain or domain != set(map(int, doc["frames"])) or intervals(driver["frame_intervals"]) != domain:
        raise ValueError("Frames manquantes / frame_intervals incohérents")
    actual = defaultdict(set)
    for idx, frame in doc["frames"].items():
        for key in frame.get("actions", {}):
            actual[key].add(int(idx))
    actions = {}
    for key in sorted(set(doc["actions"]) | actual.keys()):
        item = doc["actions"].get(key, {})
        name = item.get("type") or "UNKNOWN_ID"
        if item and intervals(item["frame_intervals"]) != actual[key]:
            raise ValueError(f"Action {key} incohérente entre frames et intervalles")
        actions[key] = name
    return dict(schema=schema, frame_intervals=doc["frame_intervals"], frames=len(domain),
                actions=actions, **{key: meta[key] for key in ("glasses", "age", "gender")})


def probe(path: Path, full: bool) -> Record:
    cap = cv2.VideoCapture(str(path))
    try:
        w, h, fps, n = (cap.get(i) for i in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                            cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT))
        if not all(math.isfinite(x) and x > 0 for x in (w, h, fps, n)):
            raise ValueError("En-tête illisible")
        if full:
            count = 0
            while cap.grab():
                count += 1
            if count != int(n):
                raise ValueError(f"Troncature possible : {count}/{int(n)} images")
        else:
            for idx in (0, int(n)//2, int(n)-1):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                if not cap.read()[0]:
                    raise ValueError(f"Décodage impossible à {idx}")
        return dict(path=path.as_posix(), fps=fps, width=int(w), height=int(h), frames=int(n))
    finally:
        cap.release()


def inspect(path: Path, subject: int, full: bool) -> Record:
    session = path.stem.removesuffix("_rgb_ann_drowsiness")
    row: Record = dict(session=session, subject_id=subject, annotation=path.as_posix(),
                       warnings=[], errors=[], videos={})
    try:
        doc = load(path)["openlabel"]
        row.update(validate(doc, subject))
        for key, name in row["actions"].items():
            if name == "UNKNOWN_ID":
                row["warnings"].append(f"UNKNOWN_ID {key} à valider")
        for stream, entry in doc["streams"].items():
            props = entry["stream_properties"]
            name = Path(entry["uri"]).name
            video = path.parent / name
            if not name.startswith(session + "_rgb_"):
                raise ValueError(f"URI d'une autre session : {name}")
            if not video.is_file():
                row["warnings" if stream == "hands_camera" else "errors"].append(f"{stream} absente")
                continue
            info = probe(video, full)
            info["shift"] = props["sync"]["frame_shift"]
            row["videos"][stream] = info
            intr = props["intrinsics_pinhole"]
            if (info["frames"], info["width"], info["height"]) != (
                    props["total_frames"], intr["width_px"], intr["height_px"]):
                row["errors"].append(f"{stream} différente des propriétés JSON")
            delta = info["frames"] + info["shift"] - 1 - max(intervals(doc["frame_intervals"]))
            if delta:
                row["warnings"].append(f"{stream} écart fin après décalage {delta:+d} image(s)")
        if "face_camera" not in row["videos"] or "body_camera" not in row["videos"]:
            raise ValueError("Vue face ou body non appariée")
        mosaic = probe(path.parent / f"{session}_rgb_mosaic.avi", full)
        row["videos"]["mosaic"] = mosaic
        row["warnings"].append("mosaic appariée par nom uniquement (hors streams)")
        if mosaic["frames"] != row["frames"] or len({v["fps"] for v in row["videos"].values()}) > 1:
            row["warnings"].append("Vérifier fréquence ou longueur mosaïque")
    except json.JSONDecodeError as exc:
        row["errors"].append(f"JSON invalide ou tronqué : {exc}")
    except (KeyError, ValueError, TypeError, AttributeError, OSError, cv2.error) as exc:
        row["errors"].append(str(exc))
    return row


def audit(full: bool = True) -> Record:
    cfg = config()
    rows, errors = [], []
    mappings = defaultdict(set)
    dirs = sorted(RAW.glob("*/s5"), key=lambda x: x.parent.name)
    if {p.parent.name for p in dirs} != set(map(str, cfg["subjects"])):
        errors.append("Sujets différents de configs/pipeline.yaml")
    for folder in dirs:
        files = sorted(folder.glob("*.json"))
        if not files:
            errors.append(f"{folder} sans annotation")
        matched = set()
        for path in files:
            logging.info("Contrôle de %s", path.name)
            row = inspect(path, int(folder.parent.name), full)
            rows.append(row)
            for key, name in row.get("actions", {}).items():
                mappings[key].add(name)
            matched.update(v["path"] for v in row["videos"].values())
        for file in folder.iterdir():
            if file.suffix.lower() in (".mp4", ".avi", ".mkv") and file.as_posix() not in matched:
                errors.append(f"Vidéo non appariée : {file.as_posix()}")
    result = dict(full_decode=full, errors=errors, sessions=rows,
                  action_ids={k: sorted(v) for k, v in mappings.items()})
    save(AUDIT, result)
    lines = ["# Audit DMD s5", "", f"{len(dirs)} sujets, {len(rows)} sessions, "
             f"{sum(len(r['videos']) for r in rows)} vidéos appariées. "
             + ("Décodage intégral." if full else "Sondage début, milieu et fin."), "",
             "| Session | Sujet | Lunettes | Âge | Genre | Images JSON |",
             "|---|---:|---|---:|---|---:|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "?")) for k in
                     ("session", "subject_id", "glasses", "age", "gender", "frames")) + " |")
    lines += ["", "## Actions locales", ""]
    lines += [f"- {k} → {', '.join(v)}" for k, v in result["action_ids"].items()]
    lines += ["", "## Contrôles", ""] + errors
    for r in rows:
        lines += ["", "### " + r["session"], ""]
        lines += [f"- {k} : {v['width']}×{v['height']}, {v['fps']} FPS, {v['frames']} images, "
                  f"décalage {v.get('shift', 'non déclaré')}" for k, v in r["videos"].items()]
        lines += ["- Erreur : " + s for s in r["errors"]] + ["- " + s for s in r["warnings"]]
    (REPORTS / "dmd_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Sonder trois images par vidéo")
    report = audit(not parser.parse_args().quick)
    if report["errors"] or any(s["errors"] for s in report["sessions"]):
        raise SystemExit("Erreurs bloquantes, voir reports/dmd_audit.md")
