"""Enregistrement horodaté et analyse locale des séquences de Vigie."""
import csv
from fractions import Fraction
import json
from pathlib import Path
from threading import Lock
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import av
import cv2
import numpy as np

import config
from src.calibrator import AutoCalibrator
from src.decision_engine import DecisionEngine
from src.detector import DrowsinessDetector

TIME_BASE = Fraction(1, 1000)
GRAPH_LOCK = Lock()


def eye_box(metrics, width, height):
    """Cadre normalisé des deux yeux, avec marge pour le zoom de relecture."""
    if not metrics.detected or metrics.landmarks_px is None:
        return None
    pts = metrics.landmarks_px[list(config.LEFT_EYE + config.RIGHT_EYE)]
    x, y = pts.mean(axis=0)
    w = min(width, height * 3, max(np.ptp(pts[:, 0]) * 1.42, np.ptp(pts[:, 1]) * 4.5, 12))
    h = w / 3
    left = np.clip(x - w / 2, 0, width - w)
    top = np.clip(y - h / 2, 0, height - h)
    return [round(float(v), 5) for v in (left / width, top / height, w / width, h / height)]


class Recording:
    def __init__(self, folder: Path):
        self.folder = folder
        self.movie = folder / "video.mp4"
        self.output = None
        self.detector = DrowsinessDetector()
        self.calibration = AutoCalibrator(webcam=True)
        self.engine = None
        self.rows = []
        self.events = []
        self.alerts = []
        self.last_level = None
        self.last_face = None
        self.last_ms = -1
        self.fallback = False

    def _write(self, frame, t):
        if self.output is None:
            self.output = av.open(str(self.movie), "w")
            self.track = self.output.add_stream("libx264", rate=30)
            h, w = frame.shape[:2]
            self.track.width, self.track.height = w - w % 2, h - h % 2
            self.track.pix_fmt = "yuv420p"
            self.track.codec_context.time_base = TIME_BASE
            self.track.options = {"preset": "veryfast", "crf": "19", "tune": "zerolatency", "g": "30"}
        image = av.VideoFrame.from_ndarray(frame, format="bgr24")
        image.pts, image.time_base = t, TIME_BASE
        self.output.mux(self.track.encode(image))

    def _finish_engine(self):
        if self.engine is None:
            return
        self.engine.finalize(self.last_ms)
        stats = self.engine.stats
        for kind, episodes in (("clignement", stats.normal_blinks), ("lent", stats.slow_blinks),
                               ("longue", stats.prolonged_closures + stats.critical_closures),
                               ("baillement", stats.yawns), ("hochement", stats.nods)):
            for e in episodes:
                self.events.append(dict(type=kind, debut_s=e.start_ms / 1000,
                                        fin_s=e.end_ms / 1000, duree_ms=e.duration_ms, niveau=e.level))
        self.engine = None

    def add(self, frame, t: int, reset=False):
        t = max(self.last_ms + 1, t)
        if reset:
            self._finish_engine()
            self.calibration.reset()
        self._write(frame, t)
        m = self.detector.process(frame, t)
        ref = self.calibration.update(m, t)
        if ref and self.engine is None:
            self.engine = DecisionEngine(ref)
            self.fallback |= ref.used_fallback
        out = self.engine.update(m, t) if self.engine else None
        valid = out is not None and out.detected
        level = out.level if valid else None
        reason = out.reason if valid else ("Calibration" if m.detected else "Suivi indisponible")
        threshold = ref.ear_threshold if ref else None
        left = m.ear_left if m.detected else None
        right = m.ear_right if m.detected else None
        mar = m.mar if m.detected else None
        drop = out.pitch_delta if valid and m.head_pose_valid else None
        closed = out.eye_closed_ms / 1000 if valid else None
        # Les index 7 à 10 sont réservés aux prédictions hors sujet de la démo historique.
        row = [t/1000, m.ear if m.detected else None, mar, drop, level,
               out.closure_ratio if valid else None, reason, None, None, None, None,
               left, right, threshold, closed, eye_box(m, frame.shape[1], frame.shape[0])]
        self.rows.append(row)
        if (level or 0) > (self.last_level or 0) or (not m.detected and self.last_face is not False):
            self.alerts.append(dict(t=t/1000, level=level, title=reason))
        self.last_ms, self.last_level, self.last_face = t, level, m.detected
        return m, dict(t=t/1000, face=m.detected, threshold=threshold, fallback=self.fallback,
                       level=level, reason=reason, left=left, right=right, mar=mar, drop=drop,
                       closed=closed)

    def close(self):
        if self.output is not None:
            self.output.close()
            self.output = None
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    def finish(self):
        if not self.rows:
            raise ValueError("Aucune image lisible dans cette séquence.")
        self._finish_engine()
        self.output.mux(self.track.encode(None))
        self.close()
        with av.open(str(self.movie)) as movie:
            track = movie.streams.video[0]
            duration = float(track.duration * track.time_base)
        times = [0.] * 4
        starts = 0
        previous = None
        for i, row in enumerate(self.rows):
            level = row[4]
            if level is not None:
                end = self.rows[i+1][0] if i+1 < len(self.rows) else duration
                times[level] += max(0, end - row[0])
                starts += int(not previous and level > 0)
            previous = level
        count = len(self.rows)
        lost = sum(r[1] is None for r in self.rows)
        summary = dict(duration_s=duration, frames=count, fps=count/duration, lost=lost,
                       tracking_pct=100*(count-lost)/count, starts=starts, seconds_by_level=times,
                       fallback=self.fallback, calibrated=any(r[4] is not None for r in self.rows),
                       recall=None, false_alerts_per_hour=None)
        url = "/sessions/" + self.folder.name
        result = dict(id=self.folder.name, src=url+"/video.mp4", seconds=duration, fps=count/duration,
                      rows=self.rows, alerts=self.alerts, summary=summary,
                      events=sorted(self.events, key=lambda e:e["debut_s"]))
        (self.folder / "session.json").write_text(json.dumps(result, ensure_ascii=False,
                                                allow_nan=False, separators=(",", ":")), encoding="utf-8")
        return result


def analyze_video(source: Path, folder: Path):
    """Décode en continu et émet l'avancement, puis le résultat complet."""
    with source.open("rb") as f:
        signature = f.read(12)
    if signature[:4] == b"RIFF" and signature[8:] == b"AVI ":
        container = "avi"
    elif signature.startswith(b"\x1a\x45\xdf\xa3"):
        container = "matroska"
    elif signature[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip"):
        container = "mov"
    else:
        raise ValueError("Conteneur vidéo incompatible.")
    with av.open(str(source), format=container, options={"protocol_whitelist": "file"}) as movie:
        if not movie.streams.video:
            raise ValueError("Format incompatible. Choisissez un MP4, MOV, AVI, MKV ou WebM.")
        stream = movie.streams.video[0]
        rate = float(stream.average_rate or 30)
        if rate <= 0:
            raise ValueError("Cadence invalide.")
        duration = float(stream.duration * stream.time_base) if stream.duration else (movie.duration or 0)/av.time_base
        recording = Recording(folder)
        first = None
        try:
            for i, image in enumerate(movie.decode(stream)):
                stamp = image.time if image.time is not None else i/rate
                if first is None:
                    first = stamp
                t = round((stamp-first)*1000)
                frame = image.to_ndarray(format="bgr24")
                rotation = getattr(image, "rotation", 0) % 360
                if rotation in (90, 180, 270):
                    frame = np.ascontiguousarray(np.rot90(frame, rotation//90))
                if max(frame.shape[:2]) > 1280:
                    scale = 1280/max(frame.shape[:2])
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                recording.add(frame, t)
                if i % 15 == 0:
                    yield dict(progress=min(99, round(t/10/duration)) if duration else None, frames=i+1)
            yield dict(clip=recording.finish())
        finally:
            recording.close()


def export_bundle(folder: Path) -> Path:
    """Un export à la fois car Matplotlib partage son état au niveau du processus."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    with GRAPH_LOCK:
        dest = folder / "bilan.zip"
        if dest.exists():
            return dest
        data = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        rows = data["rows"]
        with (folder / "mesures.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["temps_s","EAR","EAR_gauche","EAR_droit","seuil","MAR","baisse_tete_deg",
                             "fermeture_s","proportion_30s","niveau","motif"])
            writer.writerows([r[i] for i in (0,1,11,12,13,2,3,14,5,4,6)] for r in rows)
        with (folder / "alertes.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["temps_s","niveau","motif"])
            writer.writerows([a["t"],a["level"],a["title"]] for a in data["alerts"])
        time = [r[0] for r in rows]
        fig = Figure(figsize=(12, 7), dpi=145, layout="constrained")
        FigureCanvasAgg(fig)
        eye, mouth, level = fig.subplots(3, 1, sharex=True)
        fig.suptitle("Vigie · Analyse de la vigilance", fontsize=17, fontweight="bold")
        for axis in (eye,mouth,level):
            axis.grid(alpha=.2)
            axis.set_xlim(0,data["seconds"])
        for index, label, color in [(11,"Œil gauche","#007c70"),(12,"Œil droit","#527bea"),(13,"Seuil","#db8624")]:
            eye.plot(time, [r[index] for r in rows], label=label, color=color, lw=1.1)
        eye.legend(ncol=3, loc="upper right")
        eye.set_ylabel("Ouverture (EAR)")
        mouth.plot(time, [r[2] for r in rows], color="#527bea")
        mouth.set_ylabel("Bouche (MAR)")
        level.step(time, [r[4] for r in rows], where="post", color="#c94459")
        level.set_yticks(range(4), ["N0","N1","N2","N3"])
        level.set_ylabel("Alerte")
        level.set_xlabel("Temps (s) · Les interruptions correspondent à la calibration ou à une perte du suivi.")
        fig.savefig(folder / "graphiques.png")
        tmp = dest.with_suffix(".part")
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            z.write(folder / "video.mp4", "video.mp4", compress_type=ZIP_STORED)
            for name in ("mesures.csv", "alertes.csv", "graphiques.png"):
                z.write(folder / name, name)
            z.writestr("bilan.json", json.dumps(data["summary"], indent=2))
            z.writestr("gestes.json", json.dumps(data["events"], indent=2))
        tmp.replace(dest)
        return dest
