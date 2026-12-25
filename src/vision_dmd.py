"""Même prétraitement pour les images BGR de l'ETL et de l'API."""
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np


def sample_video(path: Path, fps: float, target: float) -> Iterator[tuple[int, np.ndarray]]:
    """Échantillonne les indices natifs sans arrondir la période à un entier."""
    if not 0 < target <= fps:
        raise ValueError(f"FPS demandé {target} incompatible avec {fps}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.01:
            raise ValueError(f"Flux ou cadence invalide : {path}")
        index = sample = 0
        while cap.grab():
            if index == round(sample * fps / target):
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Image illisible : {path}, {index}")
                yield index, frame
                sample += 1
            index += 1
        if index < int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"Vidéo incomplète : {path}")
    finally:
        cap.release()


class Cropper:
    def __init__(self, options: dict[str, Any]):
        self.size = tuple(options["size"])
        self.mode = options["crop"]
        self.detector = None
        if self.mode == "none":
            return
        if self.mode not in ("face", "eyes"):
            raise ValueError("crop doit être eyes, face ou none")
        import mediapipe as mp
        model = Path(options["landmark_model"])
        if not model.is_file():
            raise FileNotFoundError(model)
        self.mp = mp
        vision = mp.tasks.vision
        opts = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            min_face_detection_confidence=options["confidence"], num_faces=1)
        self.detector = vision.FaceLandmarker.create_from_options(opts)

    def close(self) -> None:
        if self.detector is not None:
            self.detector.close()

    def __call__(self, frame: np.ndarray) -> np.ndarray | None:
        if self.detector is not None:
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (480, max(1, round(h * 480 / w))))
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                  data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            faces = self.detector.detect(image).face_landmarks
            if not faces:
                return None
            pts = np.array([(p.x*w, p.y*h) for p in faces[0]], dtype=np.float32)
            if self.mode == "eyes":
                left, right = pts[33], pts[263]
                delta = right - left
                distance = np.linalg.norm(delta)
                if distance < 10:
                    return None
                scale = self.size[0] * 0.73 / distance
                center = (left + right) / 2
                transform = cv2.getRotationMatrix2D(tuple(map(float, center)),
                                                    np.degrees(np.arctan2(*delta[::-1])), scale)
                transform[:, 2] += np.array(self.size) / 2 - center
                frame = cv2.warpAffine(frame, transform, self.size, borderMode=cv2.BORDER_REPLICATE)
            else:
                x, y, width, height = cv2.boundingRect(pts)
                frame = frame[max(y, 0):max(y+height, 0), max(x, 0):max(x+width, 0)]
                if not frame.size:
                    return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, self.size, interpolation=cv2.INTER_AREA)
