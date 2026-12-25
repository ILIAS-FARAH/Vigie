# -*- coding: utf-8 -*-
"""
Ingenierie des caracteristiques temporelles pour l'architecture hybride.

Le module est volontairement independant du modele : il transforme un flux
de mesures (EAR, MAR, Pitch) en vecteurs de caracteristques calcules sur une
fenetre glissante. Les meme vecteurs sont utilises :

- en temps reel par le moteur ML ;
- hors ligne par train_model.py pour construire data/dataset_features.csv.

Caracteristiques produites (voir config.FEATURE_NAMES) :
- EAR normalise par l'EAR de reference du conducteur : ear / ear_cal ;
- pitch relatif a la posture neutre calibree : pitch - pitch_cal ;
- vitesses (derivees) delta_ear, delta_mar, delta_pitch ;
- statistiques moyenne / ecart-type / min / max sur la fenetre ;
- PERCLOS glissant : proportion de frames ou EAR < seuil calibre ;
- pente de tendee (slope), taux d'ouverture buccale et taux de visage valide.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import config
from src.detector import FaceMetrics


def _finite(value) -> bool:
    """True si la valeur est un nombre fini."""
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


@dataclass
class FeatureEngineer:
    """Fenetre glissante commune au temps reel et a l'extraction hors ligne."""

    ear_reference: float
    pitch_reference: float
    ear_threshold: float
    window_size: int = config.WINDOW_SIZE
    min_valid_ratio: float = config.WINDOW_MIN_VALID_RATIO
    eps: float = config.FEATURE_EPS

    _ears: deque = field(default_factory=lambda: deque(maxlen=max(1, int(config.WINDOW_SIZE))))
    _mars: deque = field(default_factory=lambda: deque(maxlen=max(1, int(config.WINDOW_SIZE))))
    _pitches: deque = field(default_factory=lambda: deque(maxlen=max(1, int(config.WINDOW_SIZE))))
    _last_valid: Optional[tuple[float, float, float]] = None
    _frame_index: int = 0

    def __post_init__(self) -> None:
        self.window_size = max(2, int(self.window_size))
        self.ear_reference = max(float(self.eps), float(self.ear_reference))
        self.ear_threshold = float(self.ear_threshold)
        self.pitch_reference = float(self.pitch_reference)
        self._ears = deque(maxlen=self.window_size)
        self._mars = deque(maxlen=self.window_size)
        self._pitches = deque(maxlen=self.window_size)
        self._starts = [None] * 3
        self._history = deque()
        self._last_ms = None

    # ------------------------------------------------------------------
    # Boucle principale
    # ------------------------------------------------------------------
    def update(
        self,
        metrics: Optional[FaceMetrics] = None,
        timestamp_ms: int = 0,
        *,
        detected: Optional[bool] = None,
        ear: Optional[float] = None,
        mar: Optional[float] = None,
        pitch: Optional[float] = None,
    ) -> Optional[dict]:
        """
        Ajoute une frame et retourne le vecteur de caracteristiques des que
        la fenetre est remplie avec suffisamment de visages detectes.
        """
        now = int(timestamp_ms)
        if self._last_ms is not None and now - self._last_ms > config.MAX_SAMPLE_GAP_MS:
            self.reset()
        self._last_ms = now
        while self._history and self._history[0][0] < now - 6000:
            self._history.popleft()
        if metrics is not None:
            valid = bool(metrics.detected)
            ear_v = float(metrics.ear) if valid else np.nan
            mar_v = float(metrics.mar) if valid else np.nan
            pitch_v = float(metrics.pitch) if valid else np.nan
        else:
            valid = bool(detected)
            ear_v = float(ear) if ear is not None else np.nan
            mar_v = float(mar) if mar is not None else np.nan
            pitch_v = float(pitch) if pitch is not None else np.nan

        if not valid or not (_finite(ear_v) and _finite(mar_v) and _finite(pitch_v)):
            self._starts = [None] * 3
            self._last_valid = None
            self._ears.append(np.nan)
            self._mars.append(np.nan)
            self._pitches.append(np.nan)
            self._frame_index += 1
            return None

        ear_norm = ear_v / self.ear_reference
        pitch_rel = pitch_v - self.pitch_reference

        # Mémoire causale de six secondes, indépendante des niveaux prédits.
        flags = (ear_v < self.ear_threshold, mar_v > config.MAR_YAWN_THRESHOLD,
                 -pitch_rel >= config.NOD_MODERATE_DROP_DEG and
                 (metrics is None or metrics.head_pose_valid))
        for i, active in enumerate(flags):
            if not active:
                self._starts[i] = None
            elif self._starts[i] is None:
                self._starts[i] = now
        runs = [(now - t) / 1000 if t is not None else 0. for t in self._starts]
        self._history.append((now, *runs, -pitch_rel if flags[2] else 0.))

        delta_ear = 0.0
        delta_mar = 0.0
        delta_pitch = 0.0
        if self._last_valid is not None:
            last_ear, last_mar, last_pitch = self._last_valid
            delta_ear = ear_norm - last_ear / self.ear_reference
            delta_mar = mar_v - last_mar
            delta_pitch = pitch_rel - (last_pitch - self.pitch_reference)
        self._last_valid = (ear_v, mar_v, pitch_v)

        self._ears.append(ear_norm)
        self._mars.append(mar_v)
        self._pitches.append(pitch_rel)
        self._frame_index += 1

        if len(self._ears) < self.window_size:
            return None

        ear_arr = np.asarray(self._ears, dtype=float)
        mar_arr = np.asarray(self._mars, dtype=float)
        pitch_arr = np.asarray(self._pitches, dtype=float)
        valid_mask = np.isfinite(ear_arr) & np.isfinite(mar_arr) & np.isfinite(pitch_arr)
        valid_count = int(valid_mask.sum())
        if valid_count < max(2, int(np.ceil(self.window_size * self.min_valid_ratio))):
            return None

        ear_ok = ear_arr[valid_mask]
        mar_ok = mar_arr[valid_mask]
        pitch_ok = pitch_arr[valid_mask]

        perclos = float(np.mean(ear_ok < self.ear_threshold / self.ear_reference))
        mouth_open_ratio = float(np.mean(mar_ok > config.MAR_YAWN_THRESHOLD))
        face_valid_ratio = float(valid_count / self.window_size)

        peaks = np.max(np.asarray(self._history)[:, 1:], axis=0)
        features = {
            "closed_run_s": runs[0], "mouth_run_s": runs[1], "nod_run_s": runs[2],
            "closed_peak_6s": peaks[0], "mouth_peak_6s": peaks[1],
            "nod_peak_6s": peaks[2], "pitch_drop_peak_6s": peaks[3],
            "ear_norm_mean": float(np.mean(ear_ok)),
            "ear_norm_std": float(np.std(ear_ok)),
            "ear_norm_min": float(np.min(ear_ok)),
            "ear_norm_max": float(np.max(ear_ok)),
            "mar_mean": float(np.mean(mar_ok)),
            "mar_std": float(np.std(mar_ok)),
            "mar_min": float(np.min(mar_ok)),
            "mar_max": float(np.max(mar_ok)),
            "pitch_rel_mean": float(np.mean(pitch_ok)),
            "pitch_rel_std": float(np.std(pitch_ok)),
            "pitch_rel_min": float(np.min(pitch_ok)),
            "pitch_rel_max": float(np.max(pitch_ok)),
            "perclos": perclos,
            "delta_ear": float(delta_ear),
            "delta_mar": float(delta_mar),
            "delta_pitch": float(delta_pitch),
            "ear_norm_slope": self._slope(ear_ok),
            "mar_slope": self._slope(mar_ok),
            "mouth_open_ratio": mouth_open_ratio,
            "face_valid_ratio": face_valid_ratio,
        }
        return {name: self._clean(features.get(name, 0.0)) for name in config.FEATURE_NAMES}

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------
    @staticmethod
    def _slope(values: np.ndarray) -> float:
        """Pente lineaire normalisee sur la fenetre (last - first / span)."""
        if values.size < 3:
            return 0.0
        idx = np.arange(values.size, dtype=float)
        slope = float(np.polyfit(idx, values, 1)[0])
        return slope * (values.size - 1.0)

    @staticmethod
    def _clean(value: float) -> float:
        value = float(value)
        if not np.isfinite(value):
            return 0.0
        return float(np.clip(value, -1e4, 1e4))

    @property
    def is_ready(self) -> bool:
        return len(self._ears) >= self.window_size

    def feature_vector(self, features: dict) -> np.ndarray:
        """Convertit un dictionnaire en vecteur numpy ordonne."""
        return np.asarray(
            [float(features.get(name, 0.0)) for name in config.FEATURE_NAMES],
            dtype=float,
        ).reshape(1, -1)

    def reset(self) -> None:
        """Vide la fenetre (utile pour une nouvelle video ou une recalibration)."""
        self._history.clear()
        self._starts = [None] * 3
        self._last_ms = None
        self._ears.clear()
        self._mars.clear()
        self._pitches.clear()
        self._last_valid = None
        self._frame_index = 0
