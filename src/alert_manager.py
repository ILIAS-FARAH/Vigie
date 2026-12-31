# -*- coding: utf-8 -*-
"""
Gestion des alertes visuelles (HUD OpenCV) et sonores asynchrones.

Le son est joue dans un thread dedie : la boucle video n'est jamais bloquee et
conserve ses performances (R5, R6). Sur Windows, winsound.Beep est utilise ;
sur les autres plateformes, un bip terminal est emis en secours.
"""

from __future__ import annotations

import platform
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

import config
from src.calibrator import AutoCalibrator, CalibrationResult
from src.decision_engine import EngineOutput, EngineStats
from src.detector import FaceMetrics

try:  # pragma: no cover - specifique Windows
    import winsound
except ImportError:  # pragma: no cover
    winsound = None


# ---------------------------------------------------------------------------
# Son asynchrone
# ---------------------------------------------------------------------------
class SoundManager:
    """Joue des motifs sonores progressifs sans bloquer la boucle principale."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._level = 0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._is_windows = platform.system().lower() == "windows"

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="alert-sound", daemon=True
        )
        self._thread.start()

    def set_level(self, level: int) -> None:
        level = int(max(0, min(3, level)))
        with self._lock:
            if level == self._level:
                return
            self._level = level
        self._wake.set()

    def _get_level(self) -> int:
        with self._lock:
            return self._level

    def _run(self) -> None:
        while not self._stop.is_set():
            # Consommer le changement avant de lire le niveau pour eviter un double bip.
            self._wake.clear()
            level = self._get_level()
            if level <= 0:
                self._wait(level, 0.4)
                continue

            if level == 1:
                # Bip doux et court, rappele si la fatigue persiste.
                self._beep(720, 110)
                self._wait(level, config.ALERT_L1_REMINDER_S)
            elif level == 2:
                # Double tonalite repetitive.
                self._beep(980, 150)
                self._sleep(0.10)
                self._beep(980, 150)
                self._wait(level, config.ALERT_L2_REPEAT_S)
            else:
                # Alarme d'urgence repetee jusqu'au retour a l'eveil.
                self._beep(1250, 170)
                self._sleep(0.06)
                self._beep(760, 170)
                self._wait(level, config.ALERT_L3_REPEAT_S)

    def _wait(self, expected_level: int, timeout_s: float) -> None:
        """Attend un delai, mais se reveille immediatement si le niveau change."""
        self._wake.wait(timeout=timeout_s)
        self._wake.clear()
        # Si le niveau a change, la boucle repartira avec le nouveau motif.
        _ = expected_level

    def _sleep(self, duration_s: float) -> None:
        if self._stop.wait(duration_s):
            return

    def _beep(self, frequency: int, duration_ms: int) -> None:
        if self._stop.is_set():
            return
        try:
            if self._is_windows and winsound is not None:
                winsound.Beep(int(frequency), int(duration_ms))
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
                time.sleep(duration_ms / 1000.0)
        except Exception:
            # Pas de haut-parleur / API indisponible : on ne bloque pas le systeme.
            pass

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None


# ---------------------------------------------------------------------------
# HUD / Alertes visuelles
# ---------------------------------------------------------------------------
class AlertManager:
    """Combine l'etat d'alerte, le HUD OpenCV et le gestionnaire sonore."""

    def __init__(self, sound_enabled: bool = True) -> None:
        self.sound = SoundManager(enabled=sound_enabled)
        self.sound.start()
        self._level = 0
        self._level_started = time.monotonic()
        self._ear_threshold: Optional[float] = None

    def update_level(self, level: int) -> None:
        if level != self._level:
            self._level = level
            self._level_started = time.monotonic()
        self.sound.set_level(level)

    def close(self) -> None:
        self.sound.stop()

    # ------------------------------------------------------------------
    # Dessin principal
    # ------------------------------------------------------------------
    def draw(
        self,
        frame: np.ndarray,
        *,
        metrics: Optional[FaceMetrics],
        output: Optional[EngineOutput],
        calibrator: AutoCalibrator,
        stats: Optional[EngineStats],
        fps: float,
        source_label: str,
        elapsed_s: float,
        show_help: bool = True,
        calibration: Optional[CalibrationResult] = None,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = max(0.55, min(1.35, w / 640.0))
        level = 0 if output is None else output.level
        detected = bool(metrics is not None and metrics.detected)

        # Halo / vignette d'urgence
        if level >= 3 and detected:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), config.COLOR_L3, -1)
            cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)

        self._draw_border(frame, level, scale)
        self._draw_top_banner(
            frame, level, fps, source_label, scale, detected,
            calibrating=not calibrator.is_done,
        )

        if output is not None and level > 0 and output.reason:
            self._draw_reason(frame, output.reason, level, scale)

        if calibrator.is_done and calibration is not None:
            self._draw_metrics_panel(
                frame, metrics, output, stats, scale, detected
            )
        else:
            self._draw_calibration_overlay(
                frame, metrics, calibrator, scale, detected
            )

        if not detected and calibrator.is_done:
            self._draw_no_face_warning(frame, scale, metrics is not None and metrics.contrast is not None)

        if show_help:
            help_text = "Q: quitter  |  R: recalibrer" if calibrator.is_done else "Q: quitter"
            self._put_text(
                frame,
                help_text,
                (w - int(10 * scale), h - int(10 * scale)),
                scale * 0.52,
                config.COLOR_MUTED,
                anchor="br",
            )
        return frame

    # ------------------------------------------------------------------
    # Elements de HUD
    # ------------------------------------------------------------------
    @staticmethod
    def _draw_border(frame: np.ndarray, level: int, scale: float) -> None:
        h, w = frame.shape[:2]
        thickness = int((2 + level * 2.5) * scale)
        color = config.LEVEL_COLORS.get(level, config.COLOR_OK)
        if level >= 3:
            # Clignotement visuel toutes les 250 ms.
            flash = int(time.monotonic() * 4.0) % 2 == 0
            color = config.COLOR_L3 if flash else config.COLOR_WHITE
            thickness = int(9 * scale)
        cv2.rectangle(
            frame,
            (thickness // 2, thickness // 2),
            (w - thickness // 2, h - thickness // 2),
            color,
            thickness,
            cv2.LINE_AA,
        )

    def _draw_top_banner(
        self,
        frame: np.ndarray,
        level: int,
        fps: float,
        source_label: str,
        scale: float,
        detected: bool,
        calibrating: bool = False,
    ) -> None:
        h, w = frame.shape[:2]
        banner_h = int(40 * scale)
        color = config.LEVEL_COLORS.get(level, config.COLOR_OK)
        if calibrating:
            color = config.COLOR_L1
        if not detected:
            color = (80, 80, 80)
        cv2.rectangle(frame, (0, 0), (w, banner_h), color, -1)

        if calibrating:
            label = "CALIBRATION AUTOMATIQUE EN COURS"
        elif level == 0 and detected:
            label = "EVEILLE - CONDUITE NORMALE"
        elif not detected:
            label = "VISAGE NON DETECTE"
        else:
            label = config.LEVEL_LABELS.get(level, "ALERTE")

        text_color = config.COLOR_BLACK if (level in (1,) or calibrating) and detected else config.COLOR_WHITE
        if level == 3:
            flash = int(time.monotonic() * 4.0) % 2 == 0
            text_color = config.COLOR_WHITE if flash else config.COLOR_BLACK
        self._put_text(
            frame,
            label,
            (int(12 * scale), int(27 * scale)),
            scale * 0.68,
            text_color,
            thickness=max(1, int(2 * scale)),
        )

        right_text = f"FPS {fps:4.1f}"
        self._put_text(
            frame,
            right_text,
            (w - int(12 * scale), int(25 * scale)),
            scale * 0.52,
            text_color,
            anchor="tr",
        )
        if source_label:
            self._put_text(
                frame,
                source_label[:52],
                (w - int(12 * scale), int(36 * scale)),
                scale * 0.38,
                text_color,
                anchor="tr",
                alpha=0.85,
            )

    def _draw_reason(self, frame: np.ndarray, reason: str, level: int, scale: float) -> None:
        h, w = frame.shape[:2]
        y0 = int(44 * scale)
        bar_h = int(28 * scale)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, y0), (w, y0 + bar_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(
            frame,
            (0, y0),
            (int(7 * scale), y0 + bar_h),
            config.LEVEL_COLORS.get(level, config.COLOR_L3),
            -1,
        )
        self._put_text(
            frame,
            reason,
            (int(14 * scale), y0 + int(20 * scale)),
            scale * 0.56,
            config.COLOR_TEXT,
            thickness=max(1, int(1.5 * scale)),
        )

    def _draw_metrics_panel(
        self,
        frame: np.ndarray,
        metrics: Optional[FaceMetrics],
        output: Optional[EngineOutput],
        stats: Optional[EngineStats],
        scale: float,
        detected: bool,
    ) -> None:
        h, w = frame.shape[:2]
        panel_w = int(330 * scale)
        panel_h = int(174 * scale)
        x0 = int(10 * scale)
        y0 = h - panel_h - int(10 * scale)

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
        cv2.rectangle(
            frame, (x0, y0), (x0 + panel_w, y0 + panel_h),
            (80, 80, 80), max(1, int(scale)), cv2.LINE_AA,
        )

        ear = metrics.ear if metrics and metrics.detected else float("nan")
        mar = metrics.mar if metrics and metrics.detected else float("nan")
        pitch = metrics.pitch if metrics and metrics.detected else float("nan")
        pitch_delta = output.pitch_delta if output else float("nan")
        threshold = self._ear_threshold
        mar_thr = config.MAR_YAWN_THRESHOLD

        eye_color = config.COLOR_L3 if (output and output.eye_closed) else config.COLOR_TEXT
        mar_color = config.COLOR_L2 if (output and output.yawn_active) else config.COLOR_TEXT
        pitch_color = config.COLOR_L2 if (output and output.nod_active) else config.COLOR_TEXT

        line_y = y0 + int(22 * scale)
        line_gap = int(21 * scale)
        font = scale * 0.50
        x_text = x0 + int(10 * scale)

        ear_text = (
            f"EAR {ear:.3f}  seuil {threshold:.3f}"
            if threshold is not None and np.isfinite(ear)
            else f"EAR {ear:.3f}" if np.isfinite(ear) else "EAR   --"
        )
        self._put_text(frame, ear_text, (x_text, line_y), font, eye_color)
        line_y += line_gap

        mar_text = (
            f"MAR {mar:.2f}  seuil {mar_thr:.2f}"
            if np.isfinite(mar) else "MAR   --"
        )
        self._put_text(frame, mar_text, (x_text, line_y), font, mar_color)
        line_y += line_gap

        if np.isfinite(pitch):
            delta_text = f"{pitch_delta:+.1f}" if np.isfinite(pitch_delta) else "--"
            pitch_text = f"PITCH {pitch:+.1f} deg  delta {delta_text}"
        else:
            pitch_text = "PITCH   --"
        self._put_text(frame, pitch_text, (x_text, line_y), font, pitch_color)
        line_y += line_gap

        if output is not None:
            if not detected or not np.isfinite(ear):
                eye_state = "Yeux : suivi indisponible"
            elif output.eye_closed:
                eye_state = f"Yeux fermes: {output.eye_closed_ms/1000:.2f} s"
            else:
                eye_state = "Yeux ouverts"
            self._put_text(
                frame, eye_state, (x_text, line_y), font,
                config.COLOR_L3 if output.eye_closed else config.COLOR_MUTED,
            )
        line_y += line_gap

        if output is not None:
            bar_w = panel_w - int(20 * scale)
            bar_x = x0 + int(10 * scale)
            # Barre de fermeture oculaire (0 -> 2 s)
            self._draw_progress_bar(
                frame, bar_x, line_y, bar_w, int(7 * scale),
                min(1.0, output.eye_closed_ms / config.CRITICAL_CLOSURE_MS),
                config.COLOR_L2 if output.eye_closed_ms < config.CRITICAL_CLOSURE_MS else config.COLOR_L3,
            )
            line_y += int(11 * scale)
            # Barre de baillement (0 -> 2 s)
            self._draw_progress_bar(
                frame, bar_x, line_y, bar_w, int(7 * scale),
                min(1.0, output.yawn_ms / config.YAWN_MIN_MS),
                config.COLOR_L1,
            )
            line_y += int(16 * scale)

        if output is not None:
            value = "--" if output.closure_ratio is None else f"{output.closure_ratio:.0%}"
            window = config.OBSERVATION_WINDOW_MS // 1000
            trend = f"Ferm. {window}s {value}   Suivi {output.coverage:.0%}"
            self._put_text(frame, trend, (x_text, line_y), font, config.COLOR_EYE)
            line_y += line_gap
        if stats is not None:
            counters = (
                f"Clign. {len(stats.normal_blinks):3d}  "
                f"Bail. {len(stats.yawns):2d}  "
                f"Hoch. {len(stats.nods):2d}"
            )
            self._put_text(frame, counters, (x_text, line_y), font * 0.90, config.COLOR_MUTED)

    def _draw_calibration_overlay(
        self,
        frame: np.ndarray,
        metrics: Optional[FaceMetrics],
        calibrator: AutoCalibrator,
        scale: float,
        detected: bool,
    ) -> None:
        h, w = frame.shape[:2]
        panel_w = int(min(w - 20, 500 * scale))
        panel_h = int(178 * scale)
        x0 = (w - panel_w) // 2
        y0 = max(int(55 * scale), h // 2 - panel_h // 2)

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (12, 12, 12), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
        cv2.rectangle(
            frame, (x0, y0), (x0 + panel_w, y0 + panel_h),
            config.COLOR_L1, max(1, int(2 * scale)), cv2.LINE_AA,
        )

        self._put_text(
            frame, "CALIBRATION AUTOMATIQUE",
            (x0 + int(16 * scale), y0 + int(30 * scale)),
            scale * 0.66, config.COLOR_L1, thickness=max(1, int(2 * scale)),
        )
        self._put_text(
            frame, "Gardez les yeux ouverts et la tete droite",
            (x0 + int(16 * scale), y0 + int(56 * scale)),
            scale * 0.50, config.COLOR_TEXT,
        )

        if not detected:
            self._put_text(
                frame, "VISAGE NON DETECTE - placez-vous face a la camera",
                (x0 + int(16 * scale), y0 + int(86 * scale)),
                scale * 0.50, config.COLOR_L2,
            )
        elif metrics is not None:
            self._put_text(
                frame, f"EAR instantane : {metrics.ear:.3f}",
                (x0 + int(16 * scale), y0 + int(86 * scale)),
                scale * 0.52, config.COLOR_TEXT,
            )

        progress = calibrator.progress(metrics.timestamp_ms if metrics else 0)
        bar_x = x0 + int(16 * scale)
        bar_y = y0 + int(108 * scale)
        bar_w = panel_w - int(32 * scale)
        self._draw_progress_bar(frame, bar_x, bar_y, bar_w, int(12 * scale), progress, config.COLOR_L1)

        remaining = (
            calibrator.remaining_s(metrics.timestamp_ms) if metrics else
            config.CALIBRATION_DURATION_MS / 1000.0
        )
        if calibrator.progress(metrics.timestamp_ms if metrics else 0) >= 1.0:
            status = "Finalisation... (visage requis)"
        else:
            status = f"Encore {remaining:.1f} s"
        self._put_text(
            frame, status, (x0 + int(16 * scale), y0 + int(145 * scale)),
            scale * 0.52, config.COLOR_MUTED,
        )

    def _draw_no_face_warning(self, frame: np.ndarray, scale: float, masked: bool) -> None:
        h, w = frame.shape[:2]
        text = "YEUX PEU VISIBLES" if masked else "VISAGE NON DETECTE"
        self._put_text(
            frame, text, (w // 2, h // 2),
            scale * 0.62, config.COLOR_L2, anchor="bc",
            thickness=max(1, int(2 * scale)),
        )

    # ------------------------------------------------------------------
    # Helpers de dessin
    # ------------------------------------------------------------------
    @staticmethod
    def _draw_progress_bar(
        frame: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        ratio: float,
        color: tuple[int, int, int],
    ) -> None:
        ratio = float(np.clip(ratio, 0.0, 1.0))
        cv2.rectangle(frame, (x, y), (x + width, y + height), (55, 55, 55), -1)
        if ratio > 0:
            cv2.rectangle(
                frame, (x, y), (x + int(width * ratio), y + height), color, -1
            )

    @staticmethod
    def _put_text(
        frame: np.ndarray,
        text: str,
        position: tuple[int, int],
        font_scale: float,
        color: tuple[int, int, int],
        thickness: int = 1,
        anchor: str = "tl",
        alpha: float = 1.0,
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        x, y = position
        if anchor == "tr":
            x -= tw
        elif anchor == "br":
            x -= tw
            y -= th + baseline
        elif anchor == "bc":
            x -= tw // 2
        elif anchor == "bl":
            y -= th + baseline

        # Ombre legere pour la lisibilite sur tous les fonds.
        if alpha >= 1.0:
            cv2.putText(
                frame, text, (x + 1, y + 1), font, font_scale,
                (0, 0, 0), thickness + 1, cv2.LINE_AA,
            )
        cv2.putText(
            frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA
        )

    # Le seuil EAR est fourni par le moteur pour l'affichage.
    def set_ear_threshold(self, threshold: float) -> None:
        self._ear_threshold = float(threshold)
