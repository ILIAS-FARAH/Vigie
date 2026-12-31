# -*- coding: utf-8 -*-
"""
Machine a etats temporelle du systeme de detection de somnolence.

Elle transforme les mesures instantanees (EAR, MAR, Pitch) en evenements
temporels (clignement, fermeture prolongee, baillement, hochement) puis en
un niveau d'alerte progressif de 0 a 3 (R4, R7, R8, R10).

Principes :
- un clignement normal dure 100-400 ms et ne declenche aucune alerte ;
- le niveau 1 oculaire commence a 401 ms en video, 800 ms en webcam ;
- une fermeture de 1 a 2 s est une somnolence averee (niveau 2) ;
- une fermeture > 2 s ou le cumul de deux signes proches declenche le
  niveau 3 (danger critique) ;
- les niveaux redescendent seulement apres une periode de maintien, afin
  d'eviter un clignotement intempestif des alertes.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

import config
from src.calibrator import CalibrationResult
from src.detector import FaceMetrics
from src.feature_engineer import FeatureEngineer
from src.observation import Observation


# ---------------------------------------------------------------------------
# Structures de donnees
# ---------------------------------------------------------------------------
@dataclass
class EngineEvent:
    kind: str
    level: int
    message: str
    timestamp_ms: int
    duration_ms: float = 0.0
    details: dict = field(default_factory=dict)


@dataclass
class Episode:
    kind: str            # "eye", "yawn", "nod"
    start_ms: int
    end_ms: int
    duration_ms: float
    frames: int
    level: int
    peak: float          # EAR minimal / MAR maximal / pitch drop maximal


@dataclass
class EngineStats:
    normal_blinks: list[Episode] = field(default_factory=list)
    slow_blinks: list[Episode] = field(default_factory=list)
    prolonged_closures: list[Episode] = field(default_factory=list)
    critical_closures: list[Episode] = field(default_factory=list)
    yawns: list[Episode] = field(default_factory=list)
    nods: list[Episode] = field(default_factory=list)
    alert_entries: dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0, 3: 0})
    level_frames: dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0, 2: 0, 3: 0})
    max_level: int = 0
    total_frames: int = 0

    @property
    def all_eye_closures(self) -> list[Episode]:
        return (
            self.normal_blinks
            + self.slow_blinks
            + self.prolonged_closures
            + self.critical_closures
        )

    @property
    def mean_normal_blink_ms(self) -> float:
        if not self.normal_blinks:
            return 0.0
        return float(np.mean([e.duration_ms for e in self.normal_blinks]))

    @property
    def mean_normal_blink_frames(self) -> float:
        if not self.normal_blinks:
            return 0.0
        return float(np.mean([e.frames for e in self.normal_blinks]))


@dataclass
class EngineOutput:
    level: int = 0
    reason: str = ""
    detected: bool = True
    eye_closed: bool = False
    eye_closed_ms: float = 0.0
    eye_closed_frames: int = 0
    yawn_active: bool = False
    yawn_ms: float = 0.0
    nod_active: bool = False
    nod_ms: float = 0.0
    nod_delta: float = 0.0
    pitch_delta: float = 0.0
    recent_signs: list[str] = field(default_factory=list)
    events: list[EngineEvent] = field(default_factory=list)
    closure_ratio: Optional[float] = None
    coverage: float = 0.0
    ml_probability: float = 0.0   # renseigne uniquement par le moteur ML
    ml_class: int = 0             # classe brute predite par le modele


_SIGN_LABELS = {
    "eye": "fermeture des yeux",
    "yawn": "baillement",
    "nod": "hochement de tete",
}


# ---------------------------------------------------------------------------
# Moteur de decision
# ---------------------------------------------------------------------------
class DecisionEngine:
    """Suivi temporel et machine a etats des alertes."""

    def __init__(self, calibration: CalibrationResult) -> None:
        self.calibration = calibration
        self.ear_threshold = calibration.ear_threshold
        self.eye_alert_ms = (
            config.WEBCAM_EYE_ALERT_MS if calibration.webcam else config.SLOW_BLINK_MIN_MS
        )
        self.pitch_reference = calibration.pitch_reference
        self.yaw_reference = calibration.yaw_reference
        self.stats = EngineStats()

        self.observation = Observation()
        self._ratio, self._coverage = None, 0.

        # Etat oeil
        self._eye_start_ms: Optional[int] = None
        self._eye_start_frame = 0
        self._eye_frames = 0
        self._eye_min_ear = 1.0

        # Etat baillement
        self._yawn_start_ms: Optional[int] = None
        self._yawn_frames = 0
        self._yawn_max_mar = 0.0
        self._yawn_confirmed = False
        self._yawn_last_above_ms: Optional[int] = None
        self._yawn_below_since_ms: Optional[int] = None

        # Etat hochement
        self._nod_start_ms: Optional[int] = None
        self._nod_frames = 0
        self._nod_max_delta = 0.0
        self._nod_confirmed = False
        self._nod_level = 0
        self._nod_last_above_ms: Optional[int] = None
        self._nod_below_since_ms: Optional[int] = None

        # Memoire des signes recents (pour le cumul de deux signes)
        self._last_sign_seen: dict[str, int] = {}
        self._last_sign_level: dict[str, int] = {}

        # Etat des alertes
        self.level = 0
        self._level_since_ms: Optional[int] = None
        self._last_evidence_ms: Optional[int] = None
        self._last_announced_level = 0

        self._frame_index = 0
        self._last_timestamp_ms: Optional[int] = None
        self._finished = False

    # ------------------------------------------------------------------
    # Boucle principale
    # ------------------------------------------------------------------
    def update(
        self, metrics: Optional[FaceMetrics], timestamp_ms: int
    ) -> EngineOutput:
        """Met a jour l'etat a partir d'une frame (ou d'une perte de visage)."""
        if self._finished:
            return EngineOutput(level=self.level)

        now = int(timestamp_ms)
        events: list[EngineEvent] = []

        # Le cache garde les mesures numériques, sans les coordonnées du visage.
        valid = bool(metrics is not None and metrics.detected and np.isfinite(metrics.ear))
        self._ratio, self._coverage = self.observation.update(
            now, bool(metrics.ear < self.ear_threshold) if valid else None
        )
        if valid and self._last_timestamp_ms is not None and now - self._last_timestamp_ms > config.MAX_SAMPLE_GAP_MS:
            self._handle_face_lost(now, events)
        if not valid:
            self._handle_face_lost(now, events)
            output = self._make_output(now, events, detected=False)
            self._account_frame(output.level)
            self._frame_index += 1
            self._last_timestamp_ms = now
            return output

        # ------------------------- Oeil / EAR -------------------------
        is_closed = metrics.ear < self.ear_threshold
        if is_closed:
            if self._eye_start_ms is None:
                self._eye_start_ms = now
                self._eye_start_frame = self._frame_index
                self._eye_frames = 0
                self._eye_min_ear = metrics.ear
            self._eye_frames += 1
            self._eye_min_ear = min(self._eye_min_ear, metrics.ear)
            closed_ms = max(0.0, now - self._eye_start_ms)

            if closed_ms >= self.eye_alert_ms:
                self._touch_sign("eye", now, 1)
            if closed_ms >= config.PROLONGED_CLOSURE_MS:
                self._touch_sign("eye", now, 2)
            if closed_ms >= config.CRITICAL_CLOSURE_MS:
                self._touch_sign("eye", now, 3)
        else:
            if self._eye_start_ms is not None:
                events.extend(self._finish_eye_episode(now))
                self._eye_start_ms = None

        # ------------------------- Bouche / MAR ------------------------
        events.extend(self._update_yawn(metrics.mar, now))

        # ------------------------- Tete / Pitch ------------------------
        pitch_delta = self.pitch_reference - metrics.pitch  # > 0 : tete baissee
        events.extend(self._update_nod(metrics, pitch_delta, now))

        # ------------------------- Niveau d'alerte --------------------
        active, recent = self._collect_visible_signs(now)
        target, reason = self._compute_target_level(active, recent)

        old_level = self.level
        self._apply_level(target, reason, now, events)
        if self.level != old_level:
            self._log_level_transition(old_level, self.level, reason, now, events)

        output = self._make_output(now, events, detected=True)
        output.pitch_delta = float(pitch_delta)
        self._account_frame(self.level)
        self.stats.max_level = max(self.stats.max_level, self.level)
        self._frame_index += 1
        self._last_timestamp_ms = now
        return output

    # ------------------------------------------------------------------
    # Oeil
    # ------------------------------------------------------------------
    def _finish_eye_episode(self, end_ms: int) -> list[EngineEvent]:
        if self._eye_start_ms is None:
            return []
        start_ms = self._eye_start_ms
        duration_ms = float(max(0, end_ms - start_ms))
        frames = self._eye_frames
        min_ear = self._eye_min_ear
        self._eye_start_ms = None
        self._eye_frames = 0
        self._eye_min_ear = 1.0

        if frames < config.CLOSURE_NOISE_MIN_FRAMES or duration_ms < config.BLINK_MIN_MS:
            return []

        if duration_ms < self.eye_alert_ms:
            episode = Episode("eye", start_ms, end_ms, duration_ms, frames, 0, min_ear)
            self.stats.normal_blinks.append(episode)
            return [EngineEvent(
                kind="CLIGNEMENT_NORMAL",
                level=0,
                message=f"Clignement normal ({duration_ms:.0f} ms, {frames} frames)",
                timestamp_ms=end_ms,
                duration_ms=duration_ms,
                details={"frames": frames, "ear_min": round(min_ear, 4)},
            )]

        if duration_ms < config.PROLONGED_CLOSURE_MS:
            episode = Episode("eye", start_ms, end_ms, duration_ms, frames, 1, min_ear)
            self.stats.slow_blinks.append(episode)
            self._touch_sign("eye", end_ms, 1)
            return [EngineEvent(
                kind="CLIGNEMENT_LENT",
                level=1,
                message=f"Clignement lent ({duration_ms:.0f} ms, {frames} frames)",
                timestamp_ms=end_ms,
                duration_ms=duration_ms,
                details={"frames": frames, "ear_min": round(min_ear, 4)},
            )]

        if duration_ms < config.CRITICAL_CLOSURE_MS:
            episode = Episode("eye", start_ms, end_ms, duration_ms, frames, 2, min_ear)
            self.stats.prolonged_closures.append(episode)
            self._touch_sign("eye", end_ms, 2)
            return [EngineEvent(
                kind="FERMETURE_PROLONGEE",
                level=2,
                message=f"Fermeture prolongee des yeux ({duration_ms/1000:.2f} s)",
                timestamp_ms=end_ms,
                duration_ms=duration_ms,
                details={"frames": frames, "ear_min": round(min_ear, 4)},
            )]

        episode = Episode("eye", start_ms, end_ms, duration_ms, frames, 3, min_ear)
        self.stats.critical_closures.append(episode)
        self._touch_sign("eye", end_ms, 3)
        return [EngineEvent(
            kind="FERMETURE_CRITIQUE",
            level=3,
            message=f"Fermeture critique des yeux ({duration_ms/1000:.2f} s)",
            timestamp_ms=end_ms,
            duration_ms=duration_ms,
            details={"frames": frames, "ear_min": round(min_ear, 4)},
        )]

    # ------------------------------------------------------------------
    # Baillement
    # ------------------------------------------------------------------
    def _update_yawn(self, mar: float, now: int) -> list[EngineEvent]:
        events: list[EngineEvent] = []
        above = mar > config.MAR_YAWN_THRESHOLD

        if above:
            if self._yawn_start_ms is None:
                self._yawn_start_ms = now
                self._yawn_frames = 0
                self._yawn_confirmed = False
                self._yawn_max_mar = 0.0
            self._yawn_frames += 1
            self._yawn_max_mar = max(self._yawn_max_mar, mar)
            self._yawn_last_above_ms = now
            self._yawn_below_since_ms = None
            duration = max(0.0, now - self._yawn_start_ms)
            if (
                duration >= config.YAWN_MIN_MS
                and self._yawn_frames >= config.YAWN_MIN_FRAMES
            ):
                self._yawn_confirmed = True
                self._touch_sign("yawn", now, 1)
        else:
            if self._yawn_start_ms is not None:
                if self._yawn_below_since_ms is None:
                    self._yawn_below_since_ms = now
                if now - self._yawn_below_since_ms >= config.YAWN_RELEASE_MS:
                    events.extend(self._finish_yawn_episode(now))
        return events

    def _finish_yawn_episode(self, end_ms: int) -> list[EngineEvent]:
        if self._yawn_start_ms is None:
            return []
        start_ms = self._yawn_start_ms
        last_above = self._yawn_last_above_ms or end_ms
        duration_ms = float(max(0, last_above - start_ms))
        frames = self._yawn_frames
        max_mar = self._yawn_max_mar
        confirmed = self._yawn_confirmed
        self._yawn_start_ms = None
        self._yawn_frames = 0
        self._yawn_confirmed = False
        self._yawn_max_mar = 0.0
        self._yawn_last_above_ms = None
        self._yawn_below_since_ms = None

        if not confirmed:
            return []

        self._touch_sign("yawn", end_ms, 1)
        episode = Episode("yawn", start_ms, end_ms, duration_ms, frames, 1, max_mar)
        self.stats.yawns.append(episode)
        return [EngineEvent(
            kind="BAILLEMENT",
            level=1,
            message=f"Baillement detecte ({duration_ms/1000:.2f} s, MAR max {max_mar:.2f})",
            timestamp_ms=end_ms,
            duration_ms=duration_ms,
            details={"frames": frames, "mar_max": round(max_mar, 3)},
        )]

    # ------------------------------------------------------------------
    # Hochement de tete
    # ------------------------------------------------------------------
    def _update_nod(
        self, metrics: FaceMetrics, pitch_delta: float, now: int
    ) -> list[EngineEvent]:
        events: list[EngineEvent] = []
        yaw_deviation = abs(metrics.yaw - self.yaw_reference)
        pose_ok = (
            metrics.head_pose_valid
            and yaw_deviation <= config.NOD_MAX_YAW_DEVIATION_DEG
        )
        above = pose_ok and pitch_delta >= config.NOD_MODERATE_DROP_DEG

        if above:
            if self._nod_start_ms is None:
                self._nod_start_ms = now
                self._nod_frames = 0
                self._nod_confirmed = False
                self._nod_level = 0
                self._nod_max_delta = 0.0
            self._nod_frames += 1
            self._nod_max_delta = max(self._nod_max_delta, pitch_delta)
            self._nod_last_above_ms = now
            self._nod_below_since_ms = None
            duration = max(0.0, now - self._nod_start_ms)

            if duration >= config.NOD_MODERATE_MIN_MS:
                self._nod_confirmed = True
                self._nod_level = max(self._nod_level, 1)
                self._touch_sign("nod", now, self._nod_level)
            if (
                duration >= config.NOD_STRONG_MIN_MS
                and self._nod_max_delta >= config.NOD_STRONG_DROP_DEG
            ):
                self._nod_confirmed = True
                self._nod_level = 2
                self._touch_sign("nod", now, 2)
        else:
            if self._nod_start_ms is not None:
                if self._nod_below_since_ms is None:
                    self._nod_below_since_ms = now
                if now - self._nod_below_since_ms >= config.NOD_RELEASE_MS:
                    events.extend(self._finish_nod_episode(now))
        return events

    def _finish_nod_episode(self, end_ms: int) -> list[EngineEvent]:
        if self._nod_start_ms is None:
            return []
        start_ms = self._nod_start_ms
        last_above = self._nod_last_above_ms or end_ms
        duration_ms = float(max(0, last_above - start_ms))
        frames = self._nod_frames
        max_delta = self._nod_max_delta
        confirmed = self._nod_confirmed
        level = self._nod_level
        self._nod_start_ms = None
        self._nod_frames = 0
        self._nod_confirmed = False
        self._nod_level = 0
        self._nod_max_delta = 0.0
        self._nod_last_above_ms = None
        self._nod_below_since_ms = None

        if not confirmed:
            return []

        self._touch_sign("nod", end_ms, level)
        episode = Episode("nod", start_ms, end_ms, duration_ms, frames, level, max_delta)
        self.stats.nods.append(episode)
        return [EngineEvent(
            kind="HOCHEMENT_TETE",
            level=level,
            message=(
                f"Hochement de tete {'prononce' if level >= 2 else 'modere'} "
                f"({duration_ms/1000:.2f} s, chute {max_delta:.1f} deg)"
            ),
            timestamp_ms=end_ms,
            duration_ms=duration_ms,
            details={"frames": frames, "pitch_drop_deg": round(max_delta, 2)},
        )]

    # ------------------------------------------------------------------
    # Signes visibles et niveau cible
    # ------------------------------------------------------------------
    def _collect_visible_signs(self, now: int) -> tuple[dict[str, int], dict[str, int]]:
        active: dict[str, int] = {}

        if self._eye_start_ms is not None:
            closed_ms = max(0.0, now - self._eye_start_ms)
            if closed_ms >= config.CRITICAL_CLOSURE_MS:
                active["eye"] = 3
            elif closed_ms >= config.PROLONGED_CLOSURE_MS:
                active["eye"] = 2
            elif closed_ms >= self.eye_alert_ms:
                active["eye"] = 1

        if self._yawn_confirmed:
            active["yawn"] = 1
        if self._nod_confirmed:
            active["nod"] = max(1, self._nod_level)

        recent: dict[str, int] = {}
        for kind, last_ms in self._last_sign_seen.items():
            # En direct, ne pas reemettre une alerte oculaire apres reouverture.
            if self.calibration.webcam and kind == "eye" and kind not in active:
                continue
            if now - last_ms <= config.SIGN_MEMORY_MS:
                recent[kind] = max(active.get(kind, 0), self._last_sign_level.get(kind, 1))
        return active, recent

    @staticmethod
    def _compute_target_level(
        active: dict[str, int], recent: dict[str, int]
    ) -> tuple[int, str]:
        visible = dict(recent)
        for kind, level in active.items():
            visible[kind] = max(visible.get(kind, 0), level)

        if not visible:
            return 0, "Aucun signe de fatigue"

        # Cumul de deux signes simultanes ou rapproches -> danger critique
        if len(visible) >= 2:
            labels = " + ".join(_SIGN_LABELS.get(k, k) for k in visible)
            return 3, f"Cumul de signes : {labels}"

        kind = max(visible, key=visible.get)
        level = visible[kind]
        if kind == "eye":
            if level >= 3:
                return 3, "Fermeture des yeux > 2.0 s"
            if level >= 2:
                return 2, "Fermeture des yeux > 1.0 s"
            return 1, "Clignement lent / fatigue oculaire"
        if kind == "nod":
            if level >= 2:
                return 2, "Hochement de tete prononce"
            return 1, "Hochement de tete modere"
        return 1, "Baillement prolonge"

    def _apply_level(
        self, target: int, reason: str, now: int, events: list[EngineEvent]
    ) -> None:
        if target >= self.level:
            if target > self.level:
                self.level = target
                self._level_since_ms = now
            self._last_evidence_ms = now
            self._current_reason = reason
            return

        # target < level : maintenir le niveau courant avant de redescendre
        hold = config.LEVEL_HOLD_MS.get(self.level, 1500)
        if self.level >= 3:
            hold = max(hold, config.LEVEL3_RECOVERY_MS)
        if self.calibration.webcam and target == 0:
            hold = config.WEBCAM_RECOVERY_MS
        last_evidence = self._last_evidence_ms if self._last_evidence_ms is not None else now
        if now - last_evidence >= hold:
            self.level = target
            self._level_since_ms = now
            self._last_evidence_ms = now
            self._current_reason = reason

    def _log_level_transition(
        self, old: int, new: int, reason: str, now: int, events: list[EngineEvent]
    ) -> None:
        if new > old:
            self.stats.alert_entries[new] = self.stats.alert_entries.get(new, 0) + 1
            kind = f"ALERTE_NIVEAU_{new}"
            level = new
        elif new == 0:
            kind = "RETOUR_EVEIL"
            level = 0
        else:
            kind = f"DESESCALADE_NIVEAU_{new}"
            level = new

        events.append(EngineEvent(
            kind=kind,
            level=level,
            message=reason,
            timestamp_ms=now,
            details={"niveau_precedent": old, "niveau_courant": new},
        ))
        self._last_announced_level = new
        self.stats.max_level = max(self.stats.max_level, new)

    # ------------------------------------------------------------------
    # Memoire des signes
    # ------------------------------------------------------------------
    def _touch_sign(self, kind: str, now: int, level: int) -> None:
        self._last_sign_seen[kind] = now
        self._last_sign_level[kind] = level

    # ------------------------------------------------------------------
    # Perte de visage / fin de sequence
    # ------------------------------------------------------------------
    def _handle_face_lost(self, now: int, events: list[EngineEvent]) -> None:
        # Une occlusion n'est pas une fermeture des yeux : on annule l'episode
        # oculaire en cours pour ne pas produire de faux positif.
        if self._eye_start_ms is not None:
            self._eye_start_ms = None
            self._eye_frames = 0
            self._eye_min_ear = 1.0

        # Pour les baillements/hochements deja confirmes, on cloture l'episode.
        if self._yawn_start_ms is not None and self._yawn_confirmed:
            events.extend(self._finish_yawn_episode(now))
        else:
            self._reset_yawn_state()

        if self._nod_start_ms is not None and self._nod_confirmed:
            events.extend(self._finish_nod_episode(now))
        else:
            self._reset_nod_state()

        active, recent = self._collect_visible_signs(now)
        target, reason = self._compute_target_level(active, recent)
        old_level = self.level
        self._apply_level(target, reason, now, events)
        if self.level != old_level:
            self._log_level_transition(old_level, self.level, reason, now, events)

    def _reset_yawn_state(self) -> None:
        self._yawn_start_ms = None
        self._yawn_frames = 0
        self._yawn_confirmed = False
        self._yawn_max_mar = 0.0
        self._yawn_last_above_ms = None
        self._yawn_below_since_ms = None

    def _reset_nod_state(self) -> None:
        self._nod_start_ms = None
        self._nod_frames = 0
        self._nod_confirmed = False
        self._nod_level = 0
        self._nod_max_delta = 0.0
        self._nod_last_above_ms = None
        self._nod_below_since_ms = None

    def finalize(self, timestamp_ms: Optional[int] = None) -> list[EngineEvent]:
        """Cloture proprement les episodes encore ouverts en fin de video."""
        if self._finished:
            return []
        now = int(timestamp_ms if timestamp_ms is not None else (
            self._last_timestamp_ms or 0
        ))
        events: list[EngineEvent] = []
        if self._eye_start_ms is not None:
            events.extend(self._finish_eye_episode(now))
        if self._yawn_start_ms is not None:
            events.extend(self._finish_yawn_episode(now))
        if self._nod_start_ms is not None:
            events.extend(self._finish_nod_episode(now))
        self._finished = True
        return events

    # ------------------------------------------------------------------
    # Sortie
    # ------------------------------------------------------------------
    def _make_output(
        self, now: int, events: list[EngineEvent], detected: bool
    ) -> EngineOutput:
        eye_closed_ms = 0.0
        if self._eye_start_ms is not None:
            eye_closed_ms = max(0.0, now - self._eye_start_ms)
        yawn_ms = 0.0
        if self._yawn_start_ms is not None and self._yawn_below_since_ms is None:
            yawn_ms = max(0.0, now - self._yawn_start_ms)
        nod_ms = 0.0
        if self._nod_start_ms is not None and self._nod_below_since_ms is None:
            nod_ms = max(0.0, now - self._nod_start_ms)

        active, recent = self._collect_visible_signs(now)
        visible = dict(recent)
        visible.update({k: max(v, visible.get(k, 0)) for k, v in active.items()})

        reason = getattr(self, "_current_reason", "")
        if self.level == 0:
            reason = "Aucun signe de fatigue"
        elif not reason:
            reason = self._compute_target_level(active, recent)[1]

        return EngineOutput(
            level=self.level,
            reason=reason,
            detected=detected,
            closure_ratio=self._ratio,
            coverage=self._coverage,
            eye_closed=self._eye_start_ms is not None,
            eye_closed_ms=eye_closed_ms,
            eye_closed_frames=self._eye_frames,
            yawn_active=self._yawn_confirmed,
            yawn_ms=yawn_ms,
            nod_active=self._nod_confirmed,
            nod_ms=nod_ms,
            nod_delta=self._nod_max_delta if self._nod_confirmed else 0.0,
            recent_signs=list(visible.keys()),
            events=events,
        )

    def _account_frame(self, level: int) -> None:
        self.stats.total_frames += 1
        self.stats.level_frames[level] = self.stats.level_frames.get(level, 0) + 1

    # ------------------------------------------------------------------
    # Accesseurs utiles aux rapports
    # ------------------------------------------------------------------
    @property
    def alert_entries(self) -> dict[int, int]:
        return self.stats.alert_entries

    @property
    def normal_blinks(self) -> list[Episode]:
        return self.stats.normal_blinks

    @property
    def prolonged_closures(self) -> list[Episode]:
        return self.stats.prolonged_closures

    @property
    def critical_closures(self) -> list[Episode]:
        return self.stats.critical_closures

    @property
    def yawns(self) -> list[Episode]:
        return self.stats.yawns

    @property
    def nods(self) -> list[Episode]:
        return self.stats.nods


# ---------------------------------------------------------------------------
# Chargement du modele ML
# ---------------------------------------------------------------------------
def load_drowsiness_model(
    model_path: Path = config.DROWSINESS_MODEL_PATH,
) -> dict[str, Any]:
    """Charge le bundle joblib produit par train_model.py."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise RuntimeError(
            "Modele ML introuvable : "
            f"{model_path}\n"
            "Generez-le avec : python main.py --extract-features --train"
        )
    try:
        payload = joblib.load(model_path)
    except Exception as exc:  # pragma: no cover - dépend du fichier sauvegarde
        raise RuntimeError(f"Impossible de charger le modele ML : {exc}") from exc

    if isinstance(payload, dict):
        pipeline = payload.get("pipeline") or payload.get("model")
        feature_names = list(payload.get("feature_names") or config.FEATURE_NAMES)
        model_name = str(payload.get("model_name", "RandomForest"))
    else:
        pipeline = payload
        feature_names = list(config.FEATURE_NAMES)
        model_name = type(pipeline).__name__

    if pipeline is None or not hasattr(pipeline, "predict_proba"):
        raise RuntimeError("Le fichier modele ne contient pas de classifieur valide.")

    return {
        "pipeline": pipeline,
        "feature_names": feature_names,
        "model_name": model_name,
        "smoothing": payload.get("smoothing") if isinstance(payload, dict) else None,
        "classes": [int(c) for c in np.asarray(pipeline.classes_, dtype=int)],
    }


# ---------------------------------------------------------------------------
# Moteur de decision ML (alternative au moteur de regles)
# ---------------------------------------------------------------------------
class MLPostProcessor:
    """Même lissage causal pour la validation hors sujet et le mode direct."""

    def __init__(self, classes, name, n_features, stats=None, smoothing=None):
        self.settings = smoothing or dict(alpha=config.ML_EMA_ALPHA, votes=config.ML_VOTE_WINDOW,
                                         hold_ms=config.ML_HOLD_MS,
                                         critical_hold_ms=config.LEVEL3_RECOVERY_MS)
        self.classes = list(map(int, classes))
        self.model_name = name
        self.stats = stats if stats is not None else EngineStats()
        self.level = 0
        self._current_reason = "ML : attente de la premiere fenetre complete"
        self._level_since_ms: Optional[int] = None
        self._last_evidence_ms: Optional[int] = None
        self._finished = False
        self._last_timestamp_ms = 0

        self._ema_probs: Optional[np.ndarray] = None
        self._votes: deque[int] = deque(maxlen=max(1, int(self.settings["votes"])))
        self._prob_sums = np.zeros(len(self.classes), dtype=float)
        self._prob_count = 0
        self._pred_counts: Counter[int] = Counter()
        self._last_probability = 0.0
        self._last_class = 0

        self.ml_info: dict[str, Any] = {
            "model": self.model_name,
            "classes": self.classes,
            "features": n_features,
            "window_size": config.WINDOW_SIZE,
            "vote_window": self.settings["votes"],
            "ema_alpha": self.settings["alpha"],
            "prob_mean": 0.0,
            "pred_counts": {},
            "last_probability": 0.0,
        }

    def apply_scores(self, probabilities, now, events):
        if now - self._last_timestamp_ms > config.MAX_SAMPLE_GAP_MS:
            self._votes.clear()
            self._ema_probs = None
        self._last_timestamp_ms = now
        if probabilities is not None:
            if self._ema_probs is None or self._ema_probs.size != probabilities.size:
                self._ema_probs = probabilities.copy()
            else:
                alpha = float(self.settings["alpha"])
                self._ema_probs = alpha * probabilities + (1.0 - alpha) * self._ema_probs

            self._prob_sums += self._ema_probs
            self._prob_count += 1
            best_idx = int(np.argmax(self._ema_probs))
            raw_class = int(self.classes[best_idx]) if self.classes else best_idx

            self._votes.append(raw_class)
            majority = Counter(self._votes).most_common(1)[0][0]
            confidence = float(self._ema_probs[self.classes.index(majority)])
            self._pred_counts[majority] += 1
            target = self._map_class_to_level(majority)
            if target > 0 and confidence < float(config.ML_MIN_CONFIDENCE):
                target = 0

            self._last_probability = confidence
            self._last_class = raw_class
            label = config.ML_LABEL_NAMES.get(majority, f"classe {majority}")
            reason = (
                f"ML {self.model_name}: {label} "
                f"(P={confidence:.2f}, vote={majority}, fenetre={config.WINDOW_SIZE})"
            )
        else:
            target = 0
            reason = "ML : fenetre incomplete ou visage absent"
            self._last_probability = 0.0
            self._last_class = 0

        self._apply_level(target, reason, now, events)

        self._update_ml_info()
        return self.level

    def _map_class_to_level(self, raw_class: int) -> int:
        mapped = config.ML_PROB_LEVEL_MAP.get(int(raw_class))
        if mapped is not None:
            return int(mapped)
        # Repli pour un modele binaire 0/1 : la classe positive = somnolence.
        if len(self.classes) == 2 and int(raw_class) == max(self.classes):
            return 2
        return int(np.clip(int(raw_class), 0, 3))

    def _apply_level(
        self, target: int, reason: str, now: int, events: list[EngineEvent]
    ) -> None:
        target = int(np.clip(target, 0, 3))
        if target >= self.level:
            if target > self.level:
                old = self.level
                self.level = target
                self._level_since_ms = now
                self._transition(old, self.level, reason, events)
            self._last_evidence_ms = now
            self._current_reason = reason
            return

        hold = int(self.settings["hold_ms"])
        if self.level >= 3:
            hold = max(hold, int(self.settings["critical_hold_ms"]))
        last_evidence = (
            self._last_evidence_ms if self._last_evidence_ms is not None else now
        )
        if now - last_evidence >= hold:
            old = self.level
            self.level = target
            self._level_since_ms = now
            self._last_evidence_ms = now
            self._current_reason = reason
            if old != target:
                self._transition(old, target, reason, events)
        else:
            self._current_reason = reason

    def _transition(
        self, old: int, new: int, reason: str, events: list[EngineEvent]
    ) -> None:
        if new > old:
            kind = f"ALERTE_NIVEAU_{new}"
            level = new
            self.stats.alert_entries[new] = self.stats.alert_entries.get(new, 0) + 1
        elif new == 0:
            kind = "RETOUR_EVEIL"
            level = 0
        else:
            kind = f"DESESCALADE_NIVEAU_{new}"
            level = new
        self.stats.max_level = max(self.stats.max_level, new)
        events.append(EngineEvent(
            kind=kind,
            level=level,
            message=reason,
            timestamp_ms=self._last_timestamp_ms,
            details={
                "niveau_precedent": old,
                "niveau_courant": new,
                "strategie": "ml",
            },
        ))

    def _update_ml_info(self) -> None:
        self.ml_info["prob_mean"] = (
            float(np.max(self._prob_sums / self._prob_count))
            if self._prob_count else 0.0
        )
        self.ml_info["pred_counts"] = {
            str(int(k)): int(v) for k, v in sorted(self._pred_counts.items())
        }
        self.ml_info["last_probability"] = float(self._last_probability)
        self.ml_info["last_class"] = int(self._last_class)


class MLDecisionEngine(MLPostProcessor):
    """
    Decision par modele entraine + lissage temporel.

    Le moteur de regles reste utilise en interne uniquement pour alimenter
    les indicateurs physiologiques du rapport (clignements, baillements,
    hochements) et les jauges du HUD. Le niveau d'alerte, lui, est decide par
    le modele ML apres EMA des probabilites et vote majoritaire.
    """

    strategy = "ml"

    def __init__(
        self,
        calibration: CalibrationResult,
        model_path: Path = config.DROWSINESS_MODEL_PATH,
    ) -> None:
        self.calibration = calibration
        self.ear_threshold = calibration.ear_threshold
        self.pitch_reference = calibration.pitch_reference
        self.yaw_reference = calibration.yaw_reference

        bundle = load_drowsiness_model(model_path)
        self.pipeline = bundle["pipeline"]
        # Évite de lancer un pool de threads pour une prédiction unitaire.
        if "clf__n_jobs" in self.pipeline.get_params():
            self.pipeline.set_params(clf__n_jobs=1)
        self.feature_names = bundle["feature_names"]
        self.model_name = bundle["model_name"]
        self.classes: list[int] = bundle["classes"]

        self.feature_engineer = FeatureEngineer(
            ear_reference=calibration.ear_reference,
            pitch_reference=calibration.pitch_reference,
            ear_threshold=calibration.ear_threshold,
            window_size=config.WINDOW_SIZE,
        )

        # Le moteur baseline fournit les episodes et les mesures d'affichage.
        self._rule_engine = DecisionEngine(calibration)
        self.stats = EngineStats()
        for name in (
            "normal_blinks", "slow_blinks", "prolonged_closures",
            "critical_closures", "yawns", "nods",
        ):
            setattr(self.stats, name, getattr(self._rule_engine.stats, name))

        super().__init__(self.classes, self.model_name, len(self.feature_names), self.stats, bundle["smoothing"])

    # ------------------------------------------------------------------
    # Boucle principale
    # ------------------------------------------------------------------
    def update(
        self, metrics: Optional[FaceMetrics], timestamp_ms: int
    ) -> EngineOutput:
        if self._finished:
            return EngineOutput(level=self.level, reason=self._current_reason)

        now = int(timestamp_ms)
        rule_output = self._rule_engine.update(metrics, now)
        events = [e for e in rule_output.events if "niveau_courant" not in e.details]

        features = None
        if metrics is not None and metrics.detected:
            features = self.feature_engineer.update(metrics, now)
        else:
            # Une frame sans visage remplit la fenetre avec des valeurs invalides.
            self.feature_engineer.update(None, now)

        probabilities = None
        if features is not None:
            frame = pd.DataFrame(
                [[float(features.get(name, 0.0)) for name in self.feature_names]],
                columns=self.feature_names,
            )
            try:
                probabilities = np.asarray(
                    self.pipeline.predict_proba(frame)[0], dtype=float
                )
            except Exception as exc:  # pragma: no cover - modele corrompu
                self._current_reason = f"ML: erreur d'inference ({exc})"
                probabilities = np.zeros(len(self.classes), dtype=float)
                if probabilities.size:
                    probabilities[0] = 1.0

        self.apply_scores(probabilities, now, events)
        output = EngineOutput(
            level=self.level,
            reason=self._current_reason,
            detected=bool(rule_output.detected),
            closure_ratio=rule_output.closure_ratio,
            coverage=rule_output.coverage,
            eye_closed=rule_output.eye_closed,
            eye_closed_ms=rule_output.eye_closed_ms,
            eye_closed_frames=rule_output.eye_closed_frames,
            yawn_active=rule_output.yawn_active,
            yawn_ms=rule_output.yawn_ms,
            nod_active=rule_output.nod_active,
            nod_ms=rule_output.nod_ms,
            nod_delta=rule_output.nod_delta,
            pitch_delta=rule_output.pitch_delta,
            recent_signs=list(rule_output.recent_signs),
            events=events,
            ml_probability=self._last_probability,
            ml_class=self._last_class,
        )
        self._account_frame(self.level)
        self.stats.max_level = max(self.stats.max_level, self.level)
        return output

    # ------------------------------------------------------------------
    # Decision et lissage
    # ------------------------------------------------------------------
    def _account_frame(self, level: int) -> None:
        self.stats.total_frames += 1
        self.stats.level_frames[level] = self.stats.level_frames.get(level, 0) + 1

    # ------------------------------------------------------------------
    # Fin de sequence
    # ------------------------------------------------------------------
    def finalize(self, timestamp_ms: Optional[int] = None) -> list[EngineEvent]:
        """Cloture les episodes physiologiques ; les alertes ML restent lisses."""
        if self._finished:
            return []
        now = int(timestamp_ms if timestamp_ms is not None else self._last_timestamp_ms)
        events = self._rule_engine.finalize(now)
        self._finished = True
        return events
