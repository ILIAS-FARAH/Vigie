# -*- coding: utf-8 -*-
"""
Calibration automatique des 3 premieres secondes (R9).

Objectif : mesurer l'EAR de reference et le pitch de reference propres au
conducteur, puis fixer le seuil de fermeture selon le profil de capture.

Les clignements presents pendant la calibration sont ecartes par une moyenne
elagiee (trimmed mean) afin que la reference ne soit pas artificellement
abaissee.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import config
from src.detector import FaceMetrics


@dataclass
class CalibrationResult:
    ear_reference: float
    ear_threshold: float
    pitch_reference: float
    yaw_reference: float
    samples_ear: int
    samples_pitch: int
    start_ms: int
    end_ms: int
    used_fallback: bool = False
    webcam: bool = False

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


@dataclass
class AutoCalibrator:
    """Collecte les mesures pendant N millisecondes puis calcule les seuils."""

    duration_ms: int = config.CALIBRATION_DURATION_MS
    min_samples: int = config.CALIBRATION_MIN_SAMPLES
    max_duration_ms: int = config.CALIBRATION_MAX_DURATION_MS
    start_ms: Optional[int] = None
    result: Optional[CalibrationResult] = None
    ear_samples: list[float] = field(default_factory=list)
    pitch_samples: list[float] = field(default_factory=list)
    yaw_samples: list[float] = field(default_factory=list)
    last_face_seen_ms: Optional[int] = None
    webcam: bool = False

    # ------------------------------------------------------------------
    # Collecte
    # ------------------------------------------------------------------
    def update(self, metrics: FaceMetrics, timestamp_ms: int) -> Optional[CalibrationResult]:
        """Ajoute une frame de calibration ; finalise automatiquement."""
        if self.result is not None:
            return self.result

        timestamp_ms = int(timestamp_ms)
        if self.start_ms is None:
            self.start_ms = timestamp_ms

        elapsed = timestamp_ms - self.start_ms
        if metrics.detected:
            self.last_face_seen_ms = timestamp_ms
            if (
                np.isfinite(metrics.ear)
                and config.CALIBRATION_MIN_VALID_EAR
                <= metrics.ear
                <= config.CALIBRATION_MAX_VALID_EAR
            ):
                self.ear_samples.append(float(metrics.ear))
            if metrics.head_pose_valid and np.isfinite(metrics.pitch):
                self.pitch_samples.append(float(metrics.pitch))
            if metrics.head_pose_valid and np.isfinite(metrics.yaw):
                self.yaw_samples.append(float(metrics.yaw))

        enough_samples = (
            len(self.ear_samples) >= self.min_samples
            and len(self.pitch_samples) >= max(5, self.min_samples // 2)
        )
        if elapsed >= self.duration_ms and enough_samples:
            return self.finalize(timestamp_ms)
        if elapsed >= self.max_duration_ms:
            return self.finalize(timestamp_ms)
        return None

    def finalize(self, timestamp_ms: int) -> CalibrationResult:
        """Calcule les references et le seuil dynamique (ou les valeurs defaut)."""
        if self.result is not None:
            return self.result
        if self.start_ms is None:
            self.start_ms = int(timestamp_ms)

        used_fallback = False
        if len(self.ear_samples) >= 5:
            ear_reference = self._trimmed_mean(self.ear_samples)
        else:
            ear_reference = config.CALIBRATION_EAR_FALLBACK
            used_fallback = True

        pitch_reference = (
            float(np.median(self.pitch_samples))
            if self.pitch_samples
            else config.CALIBRATION_PITCH_FALLBACK
        )
        yaw_reference = (
            float(np.median(self.yaw_samples))
            if self.yaw_samples
            else config.CALIBRATION_YAW_FALLBACK
        )

        ratio = config.WEBCAM_EAR_CLOSED_RATIO if self.webcam else config.EAR_CLOSED_RATIO
        threshold = ear_reference * ratio
        threshold = float(
            np.clip(threshold, config.EAR_THRESHOLD_MIN, config.EAR_THRESHOLD_MAX)
        )

        self.result = CalibrationResult(
            ear_reference=float(ear_reference),
            ear_threshold=threshold,
            pitch_reference=float(pitch_reference),
            yaw_reference=float(yaw_reference),
            samples_ear=len(self.ear_samples),
            samples_pitch=len(self.pitch_samples),
            start_ms=int(self.start_ms),
            end_ms=int(timestamp_ms),
            used_fallback=used_fallback,
            webcam=self.webcam,
        )
        return self.result

    @staticmethod
    def _trimmed_mean(samples: list[float]) -> float:
        """Moyenne elagiee : ecarte les clignements et les valeurs aberrantes."""
        values = np.asarray(samples, dtype=np.float64)
        median = float(np.median(values))
        low = 0.70 * median
        high = 1.50 * median
        filtered = values[(values >= low) & (values <= high)]
        if filtered.size < 5:
            filtered = values
        return float(filtered.mean())

    # ------------------------------------------------------------------
    # Etat / HUD
    # ------------------------------------------------------------------
    @property
    def is_done(self) -> bool:
        return self.result is not None

    def elapsed_ms(self, timestamp_ms: int) -> int:
        if self.start_ms is None:
            return 0
        return max(0, int(timestamp_ms) - self.start_ms)

    def progress(self, timestamp_ms: int) -> float:
        if self.is_done:
            return 1.0
        return float(np.clip(self.elapsed_ms(timestamp_ms) / self.duration_ms, 0.0, 1.0))

    def remaining_s(self, timestamp_ms: int) -> float:
        return max(0.0, (self.duration_ms - self.elapsed_ms(timestamp_ms)) / 1000.0)

    def reset(self) -> None:
        self.start_ms = None
        self.result = None
        self.ear_samples.clear()
        self.pitch_samples.clear()
        self.yaw_samples.clear()
        self.last_face_seen_ms = None
