"""Générateur de résultats JSON, une entrée par image échantillonnée."""
from contextlib import closing
from io import BytesIO
from time import monotonic
from pathlib import Path
from typing import Any, Iterable, Iterator

import cv2
import numpy as np
import torch

from src.dmd import config
from src.eval.artifacts import load_alerts
from src.eval.episodes import ClosureTimer, CLOSED, OPEN
from config import PROLONGED_CLOSURE_MS, CRITICAL_CLOSURE_MS
from src.models.baseline import restore, tensor
from src.vision_dmd import Cropper, sample_video


class EyeAlert:
    def __init__(self, params: dict):
        self.threshold = params["threshold"]
        self.timer = ClosureTimer(params["hold_s"], 1/params["fps"] + 1/29.76)

    def update(self, t: float, score: float | None) -> int | None:
        if score is None:
            self.timer.update(t, "TRACKING_LOST")
            return None
        state = self.timer.update(t, CLOSED if score >= self.threshold else OPEN)
        if state not in ("ALERT", "ACTIVE"):
            return 0
        ms = round((t - self.timer.start)*1000, 6)
        return 1 + int(ms >= PROLONGED_CLOSURE_MS) + int(ms >= CRITICAL_CLOSURE_MS)


def predict_video_or_frames(
    source: Path | str | Iterable[np.ndarray],
    checkpoint: Path | None = None,
    *, device: str = "cpu", fps: float | None = None, subject: int = 1,
    threshold: float = 0.50
) -> Iterator[dict[str, Any]]:
    """Vidéo ou flux BGR uint8. Le seuil de fermeture s'applique aussi aux alertes."""
    if not 0 < threshold < 1:
        raise ValueError("Le seuil doit être strictement compris entre 0 et 1")
    cfg = config()
    torch.set_num_threads(cfg["training"]["cpu_threads"])
    params, weights, _ = load_alerts(subject=subject)
    if checkpoint is not None and weights is not None and checkpoint.read_bytes() != weights:
        raise ValueError("Checkpoint différent du pli calibré")
    model, bundle = restore(BytesIO(weights) if weights is not None else
                            checkpoint or Path("models/dmd/baseline.pt"), device)
    alert = EyeAlert(dict(params, threshold=threshold))
    options = bundle["sampling"]
    names = bundle["classes"]
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(path)
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        frames = sample_video(path, fps, min(fps, params["fps"]))
    else:
        if fps is not None and fps <= 0:
            raise ValueError("Cadence invalide")
        stride = max(1, (fps or params["fps"]) / params["fps"])
        def sampled():
            n = 0
            for i, frame in enumerate(source):
                if i == round(n * stride):
                    yield i, frame
                    n += 1
        frames = sampled()
    with closing(Cropper(options)) as crop, closing(frames):
        for index, frame in frames:
            if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
                    or frame.shape[2] != 3 or not frame.size):
                raise ValueError(f"Image BGR uint8 attendue à l'index {index}")
            t = index/fps if fps else monotonic()
            item = dict(frame=index, time_s=t if fps else None, calibration=params["source"],
                        threshold=alert.threshold)
            image = crop(frame)
            if image is None:
                yield dict(**item, status="TRACKING_LOST", label=None, probabilities=None,
                           level=alert.update(t, None))
                continue
            with torch.inference_mode():
                scores = model(tensor(image)[None].to(device)).softmax(1)[0]
                p = float(scores[1])
                result = dict(**item, status="OK", label=names[int(p >= alert.threshold)],
                              level=alert.update(t, p),
                              probabilities=dict(zip(names, scores.tolist())))
            yield result
