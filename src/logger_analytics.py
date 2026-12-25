# -*- coding: utf-8 -*-
"""
Journalisation R11, rapports console et livrables de la Task 2.

Contenu :
- EventLogger        : journal CSV horodate des evenements ;
- AnalyticsRecorder  : collecte frame par frame des courbes EAR/MAR/Pitch ;
- generate_ear_plot  : courbe haute resolution avec zone de calibration et
                       seuil dynamique ;
- build_report / print_report : rapport detaille par video ;
- save_comparison_table : tableau comparatif des 4 sujets (avec/sans lunettes).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.calibrator import CalibrationResult
from src.decision_engine import DecisionEngine, EngineEvent, EngineOutput, EngineStats
from src.detector import FaceMetrics


# ---------------------------------------------------------------------------
# Metadonnees
# ---------------------------------------------------------------------------
_SUBJECT_RE = re.compile(
    r"sujet\s*(\d+)[_\-\s]*(homme|femme)[_\-\s]*(avec|sans)[_\-\s]*lunettes",
    re.IGNORECASE,
)


def derive_subject_info(path: str | Path) -> tuple[str, str]:
    """Extrait le sujet et la condition 'Avec/Sans lunettes' du nom de fichier."""
    stem = Path(path).stem
    match = _SUBJECT_RE.search(stem)
    if match:
        number, sex, glasses = match.groups()
        sex_label = "Homme" if sex.lower() == "homme" else "Femme"
        glasses_label = "Avec" if glasses.lower() == "avec" else "Sans"
        return f"Sujet {number} - {sex_label}", glasses_label
    return stem, "Inconnu"


def make_meta(
    source_path: str | Path,
    *,
    fps: float,
    width: int,
    height: int,
    total_frames: int,
    session_id: str,
) -> dict:
    path = Path(source_path)
    subject, glasses = derive_subject_info(path)
    fps = float(fps) if fps and fps > 0 else config.DEFAULT_FPS
    return {
        "path": str(path),
        "video_name": path.name,
        "stem": path.stem,
        "subject": subject,
        "glasses": glasses,
        "fps": fps,
        "width": int(width),
        "height": int(height),
        "total_frames": int(total_frames),
        "duration_s": float(total_frames / fps) if total_frames else 0.0,
        "session_id": session_id,
    }


# ---------------------------------------------------------------------------
# R11 - journal CSV
# ---------------------------------------------------------------------------
CSV_HEADER = [
    "Heure",
    "Événement",
    "Niveau d'alerte",
    "Strategie",
    "Session",
    "Sujet",
    "Video",
    "Temps_video_s",
    "Duree_ms",
    "Details",
]
_OLD_CSV_HEADER = [
    "Heure", "Événement", "Niveau d'alerte", "Session", "Sujet",
    "Video", "Temps_video_s", "Duree_ms", "Details",
]


class EventLogger:
    """Ecrit chaque evenement dans logs/evenements_somnolence.csv."""

    def __init__(
        self, csv_path: Path = config.EVENTS_CSV, strategy: str = "baseline"
    ) -> None:
        self.csv_path = Path(csv_path)
        self.strategy = str(strategy)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with self.csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
                csv.writer(handle).writerow(CSV_HEADER)
            return

        # Migration transparente des anciens journaux (sans colonne Strategie).
        with self.csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        if not rows:
            self.csv_path.write_text(
                ",".join(CSV_HEADER) + "\n", encoding="utf-8-sig"
            )
            return
        if rows[0] == CSV_HEADER:
            return
        if rows[0] == _OLD_CSV_HEADER:
            migrated = [CSV_HEADER]
            for row in rows[1:]:
                if len(row) == len(_OLD_CSV_HEADER):
                    row = row[:3] + ["baseline"] + row[3:]
                migrated.append(row)
            with self.csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
                csv.writer(handle).writerows(migrated)

    def log(self, event: EngineEvent, meta: dict, video_time_s: float) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        level_label = config.LEVEL_LABELS_CSV.get(event.level, str(event.level))
        details = event.message
        if event.details:
            extra = ", ".join(f"{k}={v}" for k, v in event.details.items())
            details = f"{details} [{extra}]" if details else extra
        with self.csv_path.open("a", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                now,
                event.kind,
                level_label,
                self.strategy,
                meta.get("session_id", ""),
                meta.get("subject", ""),
                meta.get("video_name", ""),
                f"{video_time_s:.3f}",
                f"{event.duration_ms:.0f}",
                details,
            ])
            handle.flush()

    def log_system(self, kind: str, message: str, meta: dict, video_time_s: float = 0.0) -> None:
        self.log(
            EngineEvent(
                kind=kind,
                level=0,
                message=message,
                timestamp_ms=int(video_time_s * 1000),
            ),
            meta,
            video_time_s,
        )


# ---------------------------------------------------------------------------
# Collecte des courbes
# ---------------------------------------------------------------------------
class AnalyticsRecorder:
    """Conserve une ligne de mesures par frame pour les graphiques Task 2."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(
        self,
        *,
        timestamp_ms: int,
        metrics: Optional[FaceMetrics],
        output: Optional[EngineOutput],
        calibrated: bool,
        threshold: Optional[float],
        calibration_progress: float,
    ) -> None:
        detected = bool(metrics is not None and metrics.detected)
        row = {
            "t_s": timestamp_ms / 1000.0,
            "face": int(detected),
            "calibrated": int(calibrated),
            "calib_progress": float(calibration_progress),
            "ear": float(metrics.ear) if detected else np.nan,
            "ear_left": float(metrics.ear_left) if detected else np.nan,
            "ear_right": float(metrics.ear_right) if detected else np.nan,
            "mar": float(metrics.mar) if detected else np.nan,
            "pitch": float(metrics.pitch) if detected else np.nan,
            "yaw": float(metrics.yaw) if detected else np.nan,
            "roll": float(metrics.roll) if detected else np.nan,
            "ear_threshold": float(threshold) if threshold is not None else np.nan,
            "level": int(output.level) if output is not None else 0,
            "eye_closed_ms": float(output.eye_closed_ms) if output is not None else 0.0,
            "yawn_ms": float(output.yawn_ms) if output is not None else 0.0,
            "nod_ms": float(output.nod_ms) if output is not None else 0.0,
            "closure_ratio": output.closure_ratio if output else None,
            "coverage": output.coverage if output else None,
            "ml_prob": float(output.ml_probability) if output is not None else 0.0,
            "ml_class": int(output.ml_class) if output is not None else 0,
        }
        self.rows.append(row)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


# ---------------------------------------------------------------------------
# Graphique Task 2
# ---------------------------------------------------------------------------
def generate_ear_plot(
    df: pd.DataFrame,
    meta: dict,
    calibration: Optional[CalibrationResult],
    engine_stats: Optional[EngineStats],
    output_path: Path,
) -> Optional[Path]:
    """Courbe EAR + MAR + Pitch + niveau d'alerte, haute resolution."""
    if df.empty:
        return None

    try:
        plt.style.use(config.PLOT_STYLE)
    except Exception:
        pass
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(
        4, 1, figsize=config.PLOT_FIGSIZE, sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.8, 1.8, 0.9]},
    )
    ax_ear, ax_mar, ax_pitch, ax_level = axes

    t = df["t_s"].to_numpy(dtype=float)
    calib_start = calibration.start_ms / 1000.0 if calibration else 0.0
    calib_end = calibration.end_ms / 1000.0 if calibration else 0.0
    threshold = calibration.ear_threshold if calibration else None
    ear_ref = calibration.ear_reference if calibration else None
    pitch_ref = calibration.pitch_reference if calibration else None

    # -------- EAR --------
    ax_ear.plot(t, df["ear"], color="#1f77b4", linewidth=1.0, label="EAR mesure")
    if threshold is not None:
        ax_ear.axhline(
            threshold, color="#d62728", linestyle="--", linewidth=1.2,
            label=f"Seuil dynamique = {threshold:.3f} (78 %)",
        )
        ax_ear.fill_between(
            t, df["ear"].to_numpy(), threshold,
            where=(df["ear"].to_numpy() < threshold),
            color="#d62728", alpha=0.20, interpolate=True,
        )
    if ear_ref is not None:
        ax_ear.axhline(
            ear_ref, color="#2ca02c", linestyle=":", linewidth=1.1,
            label=f"EAR moyen yeux ouverts = {ear_ref:.3f}",
        )
    if calibration is not None and calib_end > calib_start:
        ax_ear.axvspan(
            calib_start, calib_end, color="#9ecae1", alpha=0.28,
            label="Zone de calibration (3 s)",
        )

    if engine_stats is not None:
        for episode in engine_stats.prolonged_closures:
            ax_ear.axvspan(
                episode.start_ms / 1000.0, episode.end_ms / 1000.0,
                color="#ff7f0e", alpha=0.18,
            )
        for episode in engine_stats.critical_closures:
            ax_ear.axvspan(
                episode.start_ms / 1000.0, episode.end_ms / 1000.0,
                color="#d62728", alpha=0.22,
            )

    ear_min = float(np.nanmin(df["ear"].to_numpy())) if df["ear"].notna().any() else None
    if ear_min is not None:
        idx = int(np.nanargmin(df["ear"].to_numpy()))
        ax_ear.scatter([t[idx]], [ear_min], color="#d62728", s=22, zorder=5)
        ax_ear.annotate(
            f"EAR min = {ear_min:.3f}",
            (t[idx], ear_min), xytext=(8, -18), textcoords="offset points",
            fontsize=8, color="#a00000",
        )
    ax_ear.set_ylabel("EAR")
    ax_ear.set_title(
        "Ouverture des yeux (EAR) - calibration et seuil dynamique",
        fontsize=11, fontweight="bold",
    )
    ax_ear.legend(loc="upper right", fontsize=7.5, ncol=2, framealpha=0.85)

    # -------- MAR --------
    ax_mar.plot(t, df["mar"], color="#9467bd", linewidth=0.9, label="MAR mesure")
    ax_mar.axhline(
        config.MAR_YAWN_THRESHOLD, color="#ff7f0e", linestyle="--", linewidth=1.1,
        label=f"Seuil baillement = {config.MAR_YAWN_THRESHOLD:.2f}",
    )
    if calibration is not None and calib_end > calib_start:
        ax_mar.axvspan(calib_start, calib_end, color="#9ecae1", alpha=0.20)
    if engine_stats is not None:
        for episode in engine_stats.yawns:
            ax_mar.axvspan(
                episode.start_ms / 1000.0, episode.end_ms / 1000.0,
                color="#ff7f0e", alpha=0.20,
            )
    ax_mar.set_ylabel("MAR")
    ax_mar.set_title("Ouverture de la bouche (MAR) et baillements detectes", fontsize=10)
    ax_mar.legend(loc="upper right", fontsize=7.5)

    # -------- Pitch --------
    ax_pitch.plot(t, df["pitch"], color="#2a9d8f", linewidth=0.9, label="Pitch mesure")
    if pitch_ref is not None:
        ax_pitch.axhline(
            pitch_ref, color="#264653", linestyle=":", linewidth=1.1,
            label=f"Pitch de reference = {pitch_ref:+.1f} deg",
        )
        ax_pitch.axhline(
            pitch_ref - config.NOD_MODERATE_DROP_DEG, color="#e9c46a",
            linestyle="--", linewidth=1.0,
            label=f"Nod moderé (-{config.NOD_MODERATE_DROP_DEG:.0f} deg)",
        )
        ax_pitch.axhline(
            pitch_ref - config.NOD_STRONG_DROP_DEG, color="#e76f51",
            linestyle="--", linewidth=1.0,
            label=f"Nod prononce (-{config.NOD_STRONG_DROP_DEG:.0f} deg)",
        )
    if calibration is not None and calib_end > calib_start:
        ax_pitch.axvspan(calib_start, calib_end, color="#9ecae1", alpha=0.20)
    if engine_stats is not None:
        for episode in engine_stats.nods:
            ax_pitch.axvspan(
                episode.start_ms / 1000.0, episode.end_ms / 1000.0,
                color="#e76f51", alpha=0.20,
            )
    ax_pitch.set_ylabel("Pitch (deg)")
    ax_pitch.set_title("Inclinaison verticale de la tete (Head Pose / solvePnP)", fontsize=10)
    ax_pitch.legend(loc="lower right", fontsize=7.5, ncol=2)

    # -------- Niveau d'alerte --------
    ax_level.step(t, df["level"], where="post", color="#d62728", linewidth=1.4)
    ax_level.fill_between(
        t, 0, df["level"].to_numpy(), step="post",
        color="#d62728", alpha=0.15,
    )
    if calibration is not None and calib_end > calib_start:
        ax_level.axvspan(calib_start, calib_end, color="#9ecae1", alpha=0.20)
    ax_level.set_yticks([0, 1, 2, 3])
    ax_level.set_ylim(-0.2, 3.2)
    ax_level.set_ylabel("Niveau")
    ax_level.set_xlabel("Temps depuis le debut de la video (s)")
    ax_level.set_title("Niveau d'alerte progresif", fontsize=10)

    subject = meta.get("subject", "")
    glasses = meta.get("glasses", "")
    ear_ref_text = f"{ear_ref:.3f}" if ear_ref is not None else "--"
    threshold_text = f"{threshold:.3f}" if threshold is not None else "--"
    fig.suptitle(
        f"Analyse temporelle - {subject} ({glasses} lunettes) - {meta.get('video_name', '')}\n"
        f"EAR moyen = {ear_ref_text} | Seuil = {threshold_text} | "
        f"Niveau max = {engine_stats.max_level if engine_stats else 0}",
        fontsize=13, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Rapports
# ---------------------------------------------------------------------------
def _episode_line(episode, index: int) -> str:
    return (
        f"    {index:02d}. {episode.start_ms/1000:7.2f} s -> "
        f"{episode.end_ms/1000:7.2f} s  ({episode.duration_ms/1000:5.2f} s, "
        f"{episode.frames:3d} frames, niveau {episode.level})"
    )


def build_report(
    *,
    meta: dict,
    df: pd.DataFrame,
    calibration: Optional[CalibrationResult],
    engine: Optional[DecisionEngine],
    processing_fps: float,
    aborted: bool = False,
) -> dict:
    stats = engine.stats if engine is not None else EngineStats()
    threshold = calibration.ear_threshold if calibration else float("nan")
    calibrated = df["calibrated"].to_numpy(dtype=bool) if not df.empty else np.array([], dtype=bool)
    ears = df["ear"].to_numpy(dtype=float) if not df.empty else np.array([], dtype=float)

    if ears.size and calibrated.size == ears.size and np.isfinite(threshold):
        mask = calibrated & np.isfinite(ears) & (ears >= threshold)
        ear_mean_open = float(np.mean(ears[mask])) if mask.any() else float(calibration.ear_reference)
        mask_all = calibrated & np.isfinite(ears)
        ear_min = float(np.min(ears[mask_all])) if mask_all.any() else float("nan")
    else:
        ear_mean_open = float(calibration.ear_reference) if calibration else float("nan")
        ear_min = float("nan")

    report = {
        "meta": meta,
        "subject": meta.get("subject", ""),
        "glasses": meta.get("glasses", ""),
        "video_name": meta.get("video_name", ""),
        "video_duration_s": float(meta.get("duration_s", 0.0)),
        "analyzed_duration_s": float(df["t_s"].iloc[-1]) if not df.empty else 0.0,
        "fps_source": float(meta.get("fps", config.DEFAULT_FPS)),
        "processing_fps": float(processing_fps),
        "frames_analyzed": int(len(df)),
        "calibration": calibration,
        "ear_reference": float(calibration.ear_reference) if calibration else float("nan"),
        "ear_threshold": float(threshold),
        "ear_mean_open": ear_mean_open,
        "ear_min": ear_min,
        "pitch_reference": float(calibration.pitch_reference) if calibration else float("nan"),
        "normal_blinks": list(stats.normal_blinks),
        "slow_blinks": list(stats.slow_blinks),
        "prolonged_closures": list(stats.prolonged_closures),
        "critical_closures": list(stats.critical_closures),
        "yawns": list(stats.yawns),
        "nods": list(stats.nods),
        "mean_blink_ms": stats.mean_normal_blink_ms,
        "mean_blink_frames": stats.mean_normal_blink_frames,
        "alert_entries": dict(stats.alert_entries),
        "level_frames": dict(stats.level_frames),
        "max_level": int(stats.max_level),
        "aborted": bool(aborted),
        "stats": stats,
        "strategy": str(getattr(engine, "strategy", "baseline")) if engine else "baseline",
        "ml_info": dict(getattr(engine, "ml_info", {}) or {}) if engine else {},
    }
    return report


def format_report(report: dict) -> str:
    meta = report["meta"]
    calibration: Optional[CalibrationResult] = report["calibration"]
    lines: list[str] = []
    sep = "=" * 78
    sub = "-" * 78

    lines.append(sep)
    lines.append("  RAPPORT D'ANALYSE - DETECTION DE LA SOMNOLENCE")
    lines.append(sep)
    lines.append(f"  Sujet              : {meta.get('subject', '')}")
    lines.append(f"  Condition          : {meta.get('glasses', '')} lunettes")
    lines.append(f"  Video              : {meta.get('video_name', '')}")
    lines.append(f"  Duree source       : {report['video_duration_s']:.2f} s")
    lines.append(f"  Duree analysee     : {report['analyzed_duration_s']:.2f} s")
    lines.append(f"  Images analysees   : {report['frames_analyzed']}")
    lines.append(f"  FPS de traitement  : {report['processing_fps']:.1f}")
    lines.append(f"  Strategie          : {report.get('strategy', 'baseline').upper()}")
    if report.get("aborted"):
        lines.append("  Statut             : interrompu par l'utilisateur")
    lines.append(sub)

    lines.append("  CALIBRATION AUTOMATIQUE (R9)")
    if calibration is not None:
        used = " (valeurs par defaut)" if calibration.used_fallback else ""
        lines.append(
            f"    EAR de reference (yeux ouverts) : {calibration.ear_reference:.4f}{used}"
        )
        lines.append(
            f"    Seuil dynamique (78 %)         : {calibration.ear_threshold:.4f}"
        )
        lines.append(
            f"    Pitch de reference             : {calibration.pitch_reference:+.2f} deg"
        )
        lines.append(
            f"    Echantillons EAR / Pitch       : {calibration.samples_ear} / "
            f"{calibration.samples_pitch}"
        )
        lines.append(
            f"    Duree de calibration           : {calibration.duration_ms/1000:.2f} s"
        )
    else:
        lines.append("    Calibration non terminee.")
    lines.append(sub)

    if report.get("strategy") == "ml" and report.get("ml_info"):
        info = report["ml_info"]
        lines.append("  MODELE ML (ARCHITECTURE HYBRIDE)")
        lines.append(f"    Modele                  : {info.get('model', 'inconnu')}")
        lines.append(f"    Classes / niveaux       : {info.get('classes', [])}")
        lines.append(
            f"    Fenetre glissante       : {info.get('window_size', config.WINDOW_SIZE)} images"
        )
        lines.append(
            f"    Lissage EMA / vote      : alpha={info.get('ema_alpha', config.ML_EMA_ALPHA)} "
            f"| vote={info.get('vote_window', config.ML_VOTE_WINDOW)}"
        )
        lines.append(f"    P moyenne (classe gagnante) : {info.get('prob_mean', 0.0):.3f}")
        lines.append(f"    Predictions par classe  : {info.get('pred_counts', {})}")
        lines.append(sub)

    lines.append("  INDICATEURS OCULAIRES (R2, R3, R4)")
    lines.append(f"    EAR moyen yeux ouverts         : {report['ear_mean_open']:.4f}")
    lines.append(f"    Seuil calibre                  : {report['ear_threshold']:.4f}")
    lines.append(f"    EAR minimal atteint            : {report['ear_min']:.4f}")
    lines.append(f"    Clignements normaux            : {len(report['normal_blinks'])}")
    lines.append(
        f"    Duree moyenne d'un clignement  : {report['mean_blink_ms']:.0f} ms / "
        f"{report['mean_blink_frames']:.1f} frames"
    )
    lines.append(f"    Clignements lents (0,4-1 s)    : {len(report['slow_blinks'])}")

    prolonged = report["prolonged_closures"] + report["critical_closures"]
    lines.append(f"    Fermetures prolongees (>= 1 s) : {len(prolonged)} episode(s)")
    for i, episode in enumerate(prolonged, start=1):
        lines.append(_episode_line(episode, i))
    if report["critical_closures"]:
        lines.append("    Dont fermetures critiques :")
        for i, episode in enumerate(report["critical_closures"], start=1):
            lines.append(_episode_line(episode, i))
    lines.append(sub)

    lines.append("  BAILLEMENTS (R7) ET HOCHEMENTS DE TETE (R8)")
    lines.append(f"    Bailllements detectes          : {len(report['yawns'])}")
    for i, episode in enumerate(report["yawns"], start=1):
        lines.append(
            f"    {i:02d}. {episode.start_ms/1000:7.2f} s -> "
            f"{episode.end_ms/1000:7.2f} s  ({episode.duration_ms/1000:5.2f} s, "
            f"MAR max {episode.peak:.2f})"
        )
    lines.append(f"    Hochements detectes            : {len(report['nods'])}")
    for i, episode in enumerate(report["nods"], start=1):
        lines.append(
            f"    {i:02d}. {episode.start_ms/1000:7.2f} s -> "
            f"{episode.end_ms/1000:7.2f} s  ({episode.duration_ms/1000:5.2f} s, "
            f"chute {episode.peak:.1f} deg, niveau {episode.level})"
        )
    lines.append(sub)

    alerts = report["alert_entries"]
    lines.append("  ALERTES PROGRESSIVES (R5, R6, R10)")
    lines.append(f"    Entrees niveau 1 (fatigue)     : {alerts.get(1, 0)}")
    lines.append(f"    Entrees niveau 2 (somnolence)  : {alerts.get(2, 0)}")
    lines.append(f"    Entrees niveau 3 (danger)      : {alerts.get(3, 0)}")
    lines.append(f"    Niveau maximal atteint         : {report['max_level']}")
    total = max(1, sum(report["level_frames"].values()))
    lines.append(
        "    Repartition du temps           : "
        + " | ".join(
            f"N{niv} {100.0 * report['level_frames'].get(niv, 0) / total:.1f} %"
            for niv in (0, 1, 2, 3)
        )
    )
    lines.append(sep)
    return "\n".join(lines)


def print_report(report: dict) -> str:
    text = format_report(report)
    print(text)
    return text


def save_text_report(text: str, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Tableau comparatif Task 2
# ---------------------------------------------------------------------------
def reports_to_dataframe(reports: list[dict]) -> pd.DataFrame:
    rows = []
    for report in reports:
        prolonged = len(report["prolonged_closures"]) + len(report["critical_closures"])
        alerts = report["alert_entries"]
        rows.append({
            "Video": report["video_name"],
            "Sujet": report["subject"],
            "Lunettes": report["glasses"],
            "Duree_video_s": round(report["video_duration_s"], 2),
            "FPS_traitement": round(report["processing_fps"], 1),
            "EAR_moyen_ouvert": round(report["ear_mean_open"], 4),
            "Seuil_EAR": round(report["ear_threshold"], 4),
            "EAR_min": round(report["ear_min"], 4),
            "Clignements_normaux": len(report["normal_blinks"]),
            "Duree_moy_clignement_ms": round(report["mean_blink_ms"], 1),
            "Duree_moy_clignement_frames": round(report["mean_blink_frames"], 2),
            "Fermetures_prolongees": prolonged,
            "Baillements": len(report["yawns"]),
            "Hochements": len(report["nods"]),
            "Alertes_N1": alerts.get(1, 0),
            "Alertes_N2": alerts.get(2, 0),
            "Alertes_N3": alerts.get(3, 0),
            "Niveau_max": report["max_level"],
        })
    return pd.DataFrame(rows)


def save_comparison_table(reports: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = reports_to_dataframe(reports)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.COMPARISON_CSV, index=False, encoding="utf-8-sig")

    numeric = [
        "Duree_video_s", "FPS_traitement", "EAR_moyen_ouvert", "Seuil_EAR",
        "EAR_min", "Clignements_normaux", "Duree_moy_clignement_ms",
        "Duree_moy_clignement_frames", "Fermetures_prolongees",
        "Baillements", "Hochements", "Alertes_N1", "Alertes_N2",
        "Alertes_N3", "Niveau_max",
    ]
    synthesis = (
        df.groupby("Lunettes", dropna=False)[numeric]
        .mean()
        .reset_index()
        .round(3)
    )
    synthesis.to_csv(config.COMPARISON_SYNTHESIS_CSV, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)
    print("  TABLEAU COMPARATIF - TASK 2")
    print("=" * 78)
    print(df.to_string(index=False))
    print("-" * 78)
    print("  SYNTHESE PAR CONDITION (avec / sans lunettes)")
    print("-" * 78)
    print(synthesis.to_string(index=False))
    print("=" * 78)

    _save_comparison_png(df, synthesis)
    return df, synthesis


def _save_comparison_png(df: pd.DataFrame, synthesis: pd.DataFrame) -> None:
    """Version PNG lisible du tableau comparatif (livrable Task 2)."""
    if df.empty:
        return

    display_df = df.drop(columns=["Video"]).copy()
    display_df.columns = [
        "Sujet", "Lunettes", "Duree\n(s)", "FPS", "EAR\nmoyen", "Seuil",
        "EAR\nmin", "Clign.\nnormaux", "Duree moy.\n(ms)",
        "Duree moy.\n(frames)", "Ferm.\nprolong.", "Baillements",
        "Hochements", "Alertes\nN1", "Alertes\nN2", "Alertes\nN3",
        "Niveau\nmax",
    ]

    fig, ax = plt.subplots(figsize=(19.5, 4.8))
    ax.axis("off")
    ax.set_title(
        "Tableau comparatif Task 2 - Detection de somnolence (YawDD)",
        fontsize=15, fontweight="bold", pad=16,
    )
    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc="center",
        loc="upper center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.4)
    table.scale(1.0, 1.55)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#264653")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            glasses = display_df.iloc[row - 1]["Lunettes"]
            cell.set_facecolor("#e8f4f8" if glasses == "Avec" else "#fdf2e9")
            if col == 16:
                level = int(display_df.iloc[row - 1]["Niveau\nmax"])
                if level >= 3:
                    cell.set_facecolor("#f8c9c9")
                elif level == 2:
                    cell.set_facecolor("#ffe0b3")
                elif level == 1:
                    cell.set_facecolor("#fff4b3")

    note = (
        "Bleu = avec lunettes | Beige = sans lunettes | Seuil = 78 % de l'EAR moyen | "
        "N1 = fatigue precoce, N2 = alerte elevee, N3 = danger critique"
    )
    fig.text(0.5, 0.015, note, ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = config.RESULTS_DIR / "tableau_comparatif.png"
    fig.savefig(out, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Comparatif Baseline vs ML (architecture hybride)
# ---------------------------------------------------------------------------
def _comparison_row(report: dict) -> dict:
    alerts = report.get("alert_entries", {})
    frames = report.get("level_frames", {})
    total = max(1, sum(frames.values()))
    ml_info = report.get("ml_info", {}) or {}
    return {
        "Strategie": "ML" if report.get("strategy") == "ml" else "Baseline",
        "Niveau_max": int(report.get("max_level", 0)),
        "Alertes_N1": int(alerts.get(1, 0)),
        "Alertes_N2": int(alerts.get(2, 0)),
        "Alertes_N3": int(alerts.get(3, 0)),
        "Clignements": len(report.get("normal_blinks", [])),
        "Clignements_lents": len(report.get("slow_blinks", [])),
        "Fermetures_prolongees": len(report.get("prolonged_closures", []))
                                 + len(report.get("critical_closures", [])),
        "Baillements": len(report.get("yawns", [])),
        "Hochements": len(report.get("nods", [])),
        "EAR_moyen": round(float(report.get("ear_mean_open", float("nan"))), 4),
        "Seuil_EAR": round(float(report.get("ear_threshold", float("nan"))), 4),
        "P_moyenne_ML": round(float(ml_info.get("prob_mean", 0.0)), 3),
        "N0_pct": round(100.0 * frames.get(0, 0) / total, 1),
        "N1_pct": round(100.0 * frames.get(1, 0) / total, 1),
        "N2_pct": round(100.0 * frames.get(2, 0) / total, 1),
        "N3_pct": round(100.0 * frames.get(3, 0) / total, 1),
    }


def save_baseline_ml_comparison(
    baseline_report: dict,
    ml_report: dict,
    baseline_df: Optional[pd.DataFrame] = None,
    ml_df: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, Path]:
    """Ecrit le resume comparatif Baseline vs ML pour une meme video."""
    df = pd.DataFrame([
        _comparison_row(baseline_report),
        _comparison_row(ml_report),
    ])
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.COMPARISON_ML_CSV, index=False, encoding="utf-8-sig")

    video = baseline_report.get("video_name", "video")
    lines = [
        "=" * 78,
        "  COMPARAISON BASELINE vs ML - ARCHITECTURE HYBRIDE",
        "=" * 78,
        f"  Video     : {video}",
        f"  Sujet     : {baseline_report.get('subject', '')}",
        f"  Modele ML : {ml_report.get('ml_info', {}).get('model', 'inconnu')}",
        "-" * 78,
        df.to_string(index=False),
        "-" * 78,
        "  Lecture : les pseudo-labels du ML proviennent de la labellisation",
        "  assistee par le moteur baseline. Remplacez-les par de vraies",
        "  annotations pour une evaluation independante.",
        "=" * 78,
    ]
    text = "\n".join(lines)
    config.COMPARISON_ML_TXT.write_text(text, encoding="utf-8")
    print("\n" + text)

    _save_hybrid_table_png(df, video)
    if baseline_df is not None and ml_df is not None:
        _save_hybrid_levels_plot(baseline_df, ml_df, video)
    return df, config.COMPARISON_ML_TXT


def _save_hybrid_table_png(df: pd.DataFrame, video: str) -> None:
    if df.empty:
        return
    labels = [
        "Strategie", "Niveau\nmax", "N1", "N2", "N3", "Clign.\nnormaux",
        "Clign.\nlents", "Ferm.\nprolongees", "Baillements", "Hochements",
        "EAR\nmoyen", "Seuil\nEAR", "P\nmoyenne", "N0\n%", "N1\n%",
        "N2\n%", "N3\n%",
    ]
    fig, ax = plt.subplots(figsize=(18.5, 3.4))
    ax.axis("off")
    ax.set_title(
        f"Baseline vs ML - {video}", fontsize=14, fontweight="bold", pad=12
    )
    table = ax.table(
        cellText=df.values, colLabels=labels, cellLoc="center", loc="upper center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1.0, 1.55)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#264653")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            is_ml = str(df.iloc[row - 1]["Strategie"]).upper() == "ML"
            cell.set_facecolor("#fdf2e9" if is_ml else "#e8f4f8")
    fig.text(
        0.5, 0.02,
        "Baseline = regles temporelles R4/R7/R8 | ML = modele entraine + EMA/vote",
        ha="center", fontsize=9, color="#444444",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(config.COMPARISON_ML_PNG, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def _save_hybrid_levels_plot(
    baseline_df: pd.DataFrame, ml_df: pd.DataFrame, video: str
) -> None:
    """Superpose les niveaux d'alerte des deux strategies au fil du temps."""
    if baseline_df.empty or ml_df.empty:
        return
    fig, ax = plt.subplots(figsize=(15, 4.2))
    for df, label, color in (
        (baseline_df, "Baseline (regles)", "#1f77b4"),
        (ml_df, "ML (modele + lissage)", "#d62728"),
    ):
        ax.step(
            df["t_s"].to_numpy(dtype=float), df["level"].to_numpy(dtype=int),
            where="post", linewidth=1.3, alpha=0.85, label=label, color=color,
        )
    ax.set_ylim(-0.2, 3.2)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Temps depuis le debut de la video (s)")
    ax.set_ylabel("Niveau d'alerte")
    ax.set_title(f"Comparaison temporelle des alertes - {video}", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(config.COMPARISON_LEVELS_PNG, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
