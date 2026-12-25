"""Mesures brutes et essais appariés de robustesse, sans stockage d'images."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

import config
from src.detector import DrowsinessDetector

CACHE = config.DATA_DIR / "mesures"
CONDITIONS = ("original", "sombre", "occlusion")


def degrade(frame, points):
    """Deux perturbations contrôlées sur la même image source."""
    dark = cv2.convertScaleAbs(frame, alpha=0.15)
    hidden = frame.copy()
    eyes = points[list(config.RIGHT_EYE + config.LEFT_EYE), :2]
    x, y, w, h = cv2.boundingRect(eyes.astype(np.float32))
    pad = max(2, round(w * .15))
    cv2.rectangle(hidden, (x-pad, y-pad), (x+w+pad, y+h+pad), (20, 20, 20), -1)
    return dark, hidden


def collect(path: Path):
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps > 0:
        raise ValueError(f"Vidéo illisible ou cadence absente {path}")
    detectors = [DrowsinessDetector() for _ in range(4)]
    rows, trials = [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i = len(rows)
            ms = int(i * 1000 / fps)
            start = perf_counter()
            m = detectors[0].process(frame, ms)
            delay = (perf_counter() - start) * 1000
            rows.append(dict(video=path.name, fps=fps, timestamp_ms=ms, face=int(m.detected), contrast=m.contrast,
                             pose=int(m.head_pose_valid), ear=m.ear, ear_left=m.ear_left,
                             ear_right=m.ear_right, mar=m.mar, pitch=m.pitch, yaw=m.yaw,
                             roll=m.roll, inference_ms=delay))
            # Un instant par seconde avec un visage localisable pour placer le masque.
            if i % max(1, round(fps)) == 0 and m.landmarks_px is not None:
                frames = (frame, *degrade(frame, m.landmarks_px))
                for name, d, img in zip(CONDITIONS, detectors[1:], frames):
                    res = d.process(img, ms)
                    trials.append(dict(video=path.name, timestamp_ms=ms, condition=name,
                                       located=int(res.landmarks_px is not None), contrast=res.contrast,
                                       face=int(res.detected), ear=res.ear if res.detected else np.nan))
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not rows or (expected and len(rows) != expected):
            raise RuntimeError(f"Décodage incomplet {path.name} ({len(rows)}/{expected})")
    finally:
        cap.release()
        for d in detectors:
            d.close()
    pd.DataFrame(rows).to_csv(CACHE / f"_metrics_{path.stem}.csv", index=False)
    pd.DataFrame(trials).to_csv(CACHE / f"essais_{path.stem}.csv", index=False)
    return path.name, len(rows), len(trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(collect, config.list_videos()):
            print(result, flush=True)
