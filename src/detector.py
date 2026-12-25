# -*- coding: utf-8 -*-
"""
Extraction des indicateurs physiologiques avec MediaPipe Face Landmarker.

- EAR  : Eye Aspect Ratio (Soukupova & Cech, 2016)
- MAR  : Mouth Aspect Ratio (inspire de Abtahi et al., 2014)
- Pitch: angle de tangage estime par cv2.solvePnP (Head Pose)

Le module est volontairement independant de la logique temporelle et de
l'affichage : il ne fait que transformer une image en mesures.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Reduit les logs natifs (LiteRT / XNNPACK) avant l'import de MediaPipe.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    FaceLandmarksConnections,
)

import config


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def ensure_face_landmarker_model(
    model_path: Path = config.FACE_LANDMARKER_MODEL,
    url: str = config.FACE_LANDMARKER_URL,
) -> Path:
    """Verifie la presence du modele .task, sinon le telecharge une fois."""
    model_path = Path(model_path)
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.part")
    try:
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(model_path)
    except Exception as exc:  # pragma: no cover - depend du reseau
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Modele MediaPipe introuvable et telechargement impossible.\n"
            f"Fichier attendu : {model_path}\n"
            f"URL : {url}\n"
            "Telechargez-le manuellement puis relancez le programme."
        ) from exc
    return model_path


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(points_px: np.ndarray, indices: tuple[int, ...]) -> float:
    """EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)."""
    p = points_px[list(indices)]
    denom = 2.0 * _dist(p[0], p[3])
    if denom < 1e-6:
        return 0.0
    return (_dist(p[1], p[5]) + _dist(p[2], p[4])) / denom


def eye_contrast(frame: np.ndarray, points: np.ndarray) -> float:
    """Écart type minimal de luminance au centre des deux yeux (échelle 0 à 255)."""
    values = []
    for indices in (config.LEFT_EYE, config.RIGHT_EYE):
        eye = points[list(indices)]
        x, y = np.rint(eye.mean(axis=0)).astype(int)
        r = max(2, round(.22 * _dist(eye[0], eye[3])))
        if min(x, y) < r or x + r >= frame.shape[1] or y + r >= frame.shape[0]:
            return 0.
        patch = frame[y-r:y+r+1, x-r:x+r+1]
        values.append(float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).std()))
    return min(values)


def mouth_aspect_ratio(points_px: np.ndarray) -> float:
    """
    MAR = ouverture verticale interne / largeur des commissures.

    La somme de trois distances verticales (gauche, centre, droite) est divisee par
    deux fois la largeur interne de la bouche.
    """
    p = points_px[list(config.MOUTH_MAR)]
    vertical = _dist(p[1], p[7]) + _dist(p[2], p[6]) + _dist(p[3], p[5])
    width = _dist(p[0], p[4])
    if width < 1e-6:
        return 0.0
    return vertical / (2.0 * width)


def _rotation_matrix_to_euler(rotation: np.ndarray) -> tuple[float, float, float]:
    """Retourne (pitch, yaw, roll) en degres pour le repere camera OpenCV."""
    pitch = np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2]))
    yaw = np.degrees(
        np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2]))
    )
    roll = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return float(pitch), float(yaw), float(roll)


# ---------------------------------------------------------------------------
# Resultat d'une frame
# ---------------------------------------------------------------------------
@dataclass
class FaceMetrics:
    detected: bool = False
    ear: float = 0.0
    ear_left: float = 0.0
    ear_right: float = 0.0
    mar: float = 0.0
    pitch: float = 0.0
    pitch_raw: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    head_pose_valid: bool = False
    timestamp_ms: int = 0
    landmarks_px: Optional[np.ndarray] = field(default=None, repr=False)
    rvec: Optional[np.ndarray] = field(default=None, repr=False)
    tvec: Optional[np.ndarray] = field(default=None, repr=False)
    camera_matrix: Optional[np.ndarray] = field(default=None, repr=False)
    contrast: Optional[float] = None  # None si aucun visage localisé


# ---------------------------------------------------------------------------
# Detector principal
# ---------------------------------------------------------------------------
class DrowsinessDetector:
    """Encapsule MediaPipe Face Landmarker et le calcul des indicateurs."""

    def __init__(
        self,
        model_path: Path = config.FACE_LANDMARKER_MODEL,
        show_full_mesh: bool = config.SHOW_FULL_MESH,
    ) -> None:
        model_path = ensure_face_landmarker_model(model_path)
        self.show_full_mesh = show_full_mesh
        self._last_timestamp_ms = -1
        self._pitch_ema: Optional[float] = None
        self._last_face_timestamp_ms: Optional[int] = None
        self._last_metrics = FaceMetrics()
        self._camera_matrix: Optional[np.ndarray] = None
        self._frame_size: Optional[tuple[int, int]] = None
        self._last_rvec: Optional[np.ndarray] = None
        self._last_tvec: Optional[np.ndarray] = None

        delegate = None
        if config.USE_CPU_ONLY:
            delegate = getattr(BaseOptions.Delegate, "CPU", None)

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path),
                delegate=delegate,
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=config.NUM_FACES,
            min_face_detection_confidence=config.MIN_FACE_DETECTION_CONFIDENCE,
            min_face_presence_confidence=config.MIN_FACE_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)
        self._model_3d = np.asarray(config.HEAD_POSE_MODEL_3D, dtype=np.float64)
        self._head_pose_ids = list(config.HEAD_POSE_LANDMARKS)

    # ------------------------------------------------------------------
    # Traitement
    # ------------------------------------------------------------------
    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceMetrics:
        """Analyse une image BGR et retourne les mesures de la frame."""
        height, width = frame_bgr.shape[:2]
        self._refresh_camera_matrix(width, height)

        # MediaPipe exige des timestamps strictement croissants.
        timestamp_ms = int(timestamp_ms)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            if (
                self._last_face_timestamp_ms is not None
                and timestamp_ms - self._last_face_timestamp_ms
                > config.FACE_LOST_RESET_MS
            ):
                self._pitch_ema = None
            return FaceMetrics(timestamp_ms=timestamp_ms, detected=False)

        # Detection d'un visage : les 478 landmarks sont normalises [0, 1].
        landmarks = result.face_landmarks[0]
        points_px = np.asarray(
            [(lm.x * width, lm.y * height) for lm in landmarks],
            dtype=np.float64,
        )

        contrast = eye_contrast(frame_bgr, points_px)
        if contrast < config.MIN_EYE_CONTRAST:
            self._pitch_ema = None
            return FaceMetrics(timestamp_ms=timestamp_ms, detected=False,
                               contrast=contrast, landmarks_px=points_px)
        ear_left = eye_aspect_ratio(points_px, config.LEFT_EYE)
        ear_right = eye_aspect_ratio(points_px, config.RIGHT_EYE)
        ear = 0.5 * (ear_left + ear_right)
        mar = mouth_aspect_ratio(points_px)

        pitch_raw, yaw, roll = self._estimate_head_pose(points_px)
        head_pose_valid = (
            self._last_rvec is not None
            and self._last_tvec is not None
            and self._head_pose_is_valid(pitch_raw, yaw)
        )

        if head_pose_valid:
            if self._pitch_ema is None:
                self._pitch_ema = pitch_raw
            else:
                alpha = config.PITCH_SMOOTHING_ALPHA
                self._pitch_ema = alpha * pitch_raw + (1.0 - alpha) * self._pitch_ema
            pitch = float(self._pitch_ema)
        else:
            pitch = float(self._pitch_ema) if self._pitch_ema is not None else 0.0

        metrics = FaceMetrics(
            detected=True, contrast=contrast,
            ear=float(ear),
            ear_left=float(ear_left),
            ear_right=float(ear_right),
            mar=float(mar),
            pitch=pitch,
            pitch_raw=float(pitch_raw),
            yaw=float(yaw),
            roll=float(roll),
            head_pose_valid=head_pose_valid,
            timestamp_ms=timestamp_ms,
            landmarks_px=points_px,
            rvec=self._last_rvec,
            tvec=self._last_tvec,
            camera_matrix=self._camera_matrix,
        )
        self._last_face_timestamp_ms = timestamp_ms
        self._last_metrics = metrics
        return metrics

    def _refresh_camera_matrix(self, width: int, height: int) -> None:
        if self._frame_size == (width, height) and self._camera_matrix is not None:
            return
        focal = float(width)
        self._camera_matrix = np.array(
            [[focal, 0.0, width / 2.0],
             [0.0, focal, height / 2.0],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._frame_size = (width, height)

    def _estimate_head_pose(
        self, points_px: np.ndarray
    ) -> tuple[float, float, float]:
        image_points = points_px[self._head_pose_ids]
        image_points = np.ascontiguousarray(image_points, dtype=np.float64)

        rvec = None
        tvec = None
        try:
            ok, rvec, tvec = cv2.solvePnP(
                self._model_3d,
                image_points,
                self._camera_matrix,
                None,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                raise cv2.error("solvePnP a echoue")
        except Exception:
            try:
                ok, rvec, tvec = cv2.solvePnP(
                    self._model_3d,
                    image_points,
                    self._camera_matrix,
                    None,
                    flags=cv2.SOLVEPNP_EPNP,
                )
                if not ok:
                    raise
            except Exception:
                self._last_rvec = None
                self._last_tvec = None
                return 0.0, 0.0, 0.0

        rotation, _ = cv2.Rodrigues(rvec)
        pitch, yaw, roll = _rotation_matrix_to_euler(rotation)
        # Le repere retenu place le visage devant la camera (Z positif).
        if float(tvec[2, 0]) <= 0.0:
            self._last_rvec = None
            self._last_tvec = None
            return 0.0, 0.0, 0.0
        self._last_rvec = rvec
        self._last_tvec = tvec
        return pitch, yaw, roll

    @staticmethod
    def _head_pose_is_valid(pitch: float, yaw: float) -> bool:
        if not (np.isfinite(pitch) and np.isfinite(yaw)):
            return False
        return (
            abs(pitch) <= config.MAX_ABS_PITCH_DEG
            and abs(yaw) <= config.MAX_ABS_YAW_DEG
        )

    # ------------------------------------------------------------------
    # Dessin
    # ------------------------------------------------------------------
    def draw_landmarks(self, frame_bgr: np.ndarray, metrics: FaceMetrics) -> None:
        """Dessine yeux, bouche, contour du visage et axe de la tete."""
        if not metrics.detected or metrics.landmarks_px is None:
            return

        points = metrics.landmarks_px.astype(np.int32)

        if self.show_full_mesh:
            self._draw_connections(
                frame_bgr,
                points,
                FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                color=(70, 90, 90),
                thickness=1,
                step=config.MESH_CONNECTION_STEP,
            )

        self._draw_connections(
            frame_bgr,
            points,
            FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL,
            color=(150, 150, 150),
            thickness=1,
        )
        self._draw_connections(
            frame_bgr,
            points,
            FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYEBROW,
            color=(150, 150, 150),
            thickness=1,
        )
        self._draw_connections(
            frame_bgr,
            points,
            FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYEBROW,
            color=(150, 150, 150),
            thickness=1,
        )
        self._draw_connections(
            frame_bgr,
            points,
            FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE,
            color=config.COLOR_EYE,
            thickness=2,
        )
        self._draw_connections(
            frame_bgr,
            points,
            FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE,
            color=config.COLOR_EYE,
            thickness=2,
        )
        self._draw_connections(
            frame_bgr,
            points,
            FaceLandmarksConnections.FACE_LANDMARKS_LIPS,
            color=config.COLOR_MOUTH,
            thickness=2,
        )

        # Points des 6 landmarks oculaires et des commissures.
        for idx in config.LEFT_EYE + config.RIGHT_EYE:
            cv2.circle(frame_bgr, tuple(points[idx]), 2, config.COLOR_EYE, -1, cv2.LINE_AA)
        for idx in (config.MOUTH_MAR[0], config.MOUTH_MAR[1], config.MOUTH_MAR[2],
                    config.MOUTH_MAR[4], config.MOUTH_MAR[6], config.MOUTH_MAR[7]):
            cv2.circle(frame_bgr, tuple(points[idx]), 2, config.COLOR_MOUTH, -1, cv2.LINE_AA)

        # Axe de la tete (Head Pose)
        if metrics.head_pose_valid and metrics.rvec is not None and metrics.tvec is not None:
            self._draw_head_axis(frame_bgr, metrics)

    @staticmethod
    def _draw_connections(
        frame: np.ndarray,
        points: np.ndarray,
        connections,
        color: tuple[int, int, int],
        thickness: int = 1,
        step: int = 1,
    ) -> None:
        for k, conn in enumerate(connections):
            if step > 1 and k % step:
                continue
            p1 = tuple(points[conn.start])
            p2 = tuple(points[conn.end])
            cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_head_axis(frame: np.ndarray, metrics: FaceMetrics) -> None:
        axis_length = 80.0
        axis_3d = np.array(
            [
                [0.0, 0.0, 0.0],
                [axis_length, 0.0, 0.0],
                [0.0, axis_length, 0.0],
                [0.0, 0.0, axis_length],
            ],
            dtype=np.float64,
        )
        try:
            projected, _ = cv2.projectPoints(
                axis_3d,
                metrics.rvec,
                metrics.tvec,
                metrics.camera_matrix,
                None,
            )
        except cv2.error:
            return
        pts = projected.reshape(-1, 2).astype(int)
        origin = tuple(pts[0])
        cv2.arrowedLine(frame, origin, tuple(pts[1]), config.COLOR_AXIS_X, 2, cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(frame, origin, tuple(pts[2]), config.COLOR_AXIS_Y, 2, cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(frame, origin, tuple(pts[3]), config.COLOR_AXIS_Z, 2, cv2.LINE_AA, tipLength=0.25)
        cv2.putText(frame, "X", tuple(pts[1] + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, config.COLOR_AXIS_X, 1, cv2.LINE_AA)
        cv2.putText(frame, "Y", tuple(pts[2] + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, config.COLOR_AXIS_Y, 1, cv2.LINE_AA)
        cv2.putText(frame, "Z", tuple(pts[3] + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, config.COLOR_AXIS_Z, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Nettoyage
    # ------------------------------------------------------------------
    def close(self) -> None:
        try:
            self.landmarker.close()
        except Exception:
            pass

    def __enter__(self) -> "DrowsinessDetector":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
