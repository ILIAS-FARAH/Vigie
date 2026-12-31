"""Construit la démonstration HTML hors ligne à partir des sorties locales."""
import json
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import pandas as pd
import config
from src.calibrator import AutoCalibrator
from src.decision_engine import DecisionEngine
from src.detector import DrowsinessDetector
from src.recording import eye_box
from train_model import _read_metrics_csv


def compare_profiles(path: Path) -> list[dict]:
    """Rejoue le même historique de mesures avec les deux profils de règles."""
    samples = _read_metrics_csv(path)
    results = []
    for webcam in (False, True):
        calibration = AutoCalibrator(webcam=webcam)
        engine = None
        starts = 0
        for sample in samples:
            if engine is None:
                ref = calibration.update(sample, sample.timestamp_ms)
                if ref is None:
                    continue
                engine = DecisionEngine(ref)
            previous = engine.level
            level = engine.update(sample, sample.timestamp_ms).level
            starts += int(previous == 0 and level > 0)
        if engine is None:
            raise ValueError(f"Calibration incomplète pour {path}")
        results.append(dict(starts=starts, frames=list(engine.stats.level_frames.values())))
    return results


def dmd_results() -> list[dict]:
    report = config.BASE_DIR / "reports/dmd_cv/pfa_cloture.md"
    if not report.exists():
        return []
    rows = []
    for line in report.read_text(encoding="utf-8").splitlines():
        cells = [part.strip() for part in line.strip("|").split("|")]
        if len(cells) == 4 and cells[0].isdigit() and "→" in cells[1]:
            before, after = map(int, cells[1].split("→"))
            rows.append(dict(subject=cells[0], before=before, after=after, recall=cells[3]))
    return rows


def encode(ffmpeg: str, source: Path, movie: Path) -> None:
    if movie.exists() and (not source.exists() or movie.stat().st_mtime >= source.stat().st_mtime):
        return
    tmp = movie.with_suffix(".part.mp4")
    subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(source), "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-threads", "4",
                    "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(tmp)], check=True)
    tmp.replace(movie)


def historical_eyes(movie: Path) -> list:
    """Conserve uniquement les cadres normalisés, synchronisés sur le MP4 lu."""
    cache = movie.with_suffix(".eyes.json")
    if cache.exists() and cache.stat().st_mtime_ns >= movie.stat().st_mtime_ns:
        return json.loads(cache.read_text(encoding="utf-8"))
    capture = cv2.VideoCapture(str(movie))
    boxes = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps:
            raise ValueError(f"Vidéo illisible : {movie}")
        with DrowsinessDetector() as detector:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                metrics = detector.process(frame, round(len(boxes) * 1000 / fps))
                boxes.append(eye_box(metrics, frame.shape[1], frame.shape[0]))
    finally:
        capture.release()
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(boxes, allow_nan=False), encoding="utf-8")
    tmp.replace(cache)
    return boxes


def main():
    out=config.BASE_DIR / "evaluation"
    dest=out/"videos"
    dest.mkdir(exist_ok=True)
    trace=pd.read_csv(out/"chronologie.csv")
    events=pd.read_csv(out/"episodes.csv")
    predictions=pd.read_csv(config.RESULTS_DIR/"predictions_hors_sujet.csv")
    columns=["memoire","apres","avant_lisse","apres_lisse"]
    trace=trace.merge(predictions[["video","time_s",*columns]].rename(columns={"time_s":"t_s"}),
                      on=["video","t_s"],how="left",validate="one_to_one")
    data=[]
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    for idx, r in enumerate(pd.read_csv(out/"synthese.csv").itertuples(),1):
        source=config.RESULTS_DIR / f"{Path(r.video).stem}_annotee.mp4"
        movie=dest/f"sequence_{idx}.mp4"
        encode(ffmpeg, source, movie)
        raw = config.DATA_VIDEOS_DIR / r.video
        if not raw.exists():
            raw = config.VIDEOS_DIR / r.video
        clean = dest / f"source_{idx}.mp4"
        if raw.exists():
            encode(ffmpeg, raw, clean)
        cache = config.DATA_DIR / "mesures" / f"_metrics_{Path(r.video).stem}.csv"
        samples = pd.read_csv(cache)
        samples["t_s"] = samples.timestamp_ms / 1000
        rows = trace.loc[trace.video==r.video,["t_s","ear","mar","chute","niveau","fermeture_30s","motif",*columns]]
        rows = rows.merge(samples[["t_s", "ear_left", "ear_right"]], on="t_s", validate="one_to_one", how="left")
        episodes=events.loc[events.video==r.video].sort_values("debut_s")
        data.append(dict(name=r.sujet.split(" - ")[0]+" · "+r.lunettes.lower()+" lunettes",
                         filename=r.video, eyes=historical_eyes(clean if clean.exists() else movie),
                         src=movie.relative_to(out).as_posix(),threshold=r.seuil,seconds=r.duree_s,
                         clean=clean.relative_to(out).as_posix() if clean.exists() else None,
                         profiles=compare_profiles(cache), fps=float(samples.fps.iloc[0]),
                         frames=len(samples), lost=int((samples.face==0).sum()),
                         rows=json.loads(rows.to_json(orient="values",double_precision=5)),
                         events=json.loads(episodes.to_json(orient="records"))))
        print(movie,flush=True)
    template=(config.BASE_DIR/"src"/"demo.html").read_text(encoding="utf-8")
    scores = pd.read_csv(out / "comparaison_n2/avant_apres.csv")
    scores = scores.loc[scores.sujet == "Ensemble"].set_index("modele")
    payload = dict(clips=data, dmd=dmd_results(), scores=json.loads(scores.to_json(orient="index")))
    for filename in ("dashboard.css", "review.js", "dashboard.js"):
        template = template.replace(f"/*{filename}*/", (config.BASE_DIR / "src" / filename).read_text(encoding="utf-8"))
    packed = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = out / "index.html"
    tmp = page.with_suffix(".tmp")
    tmp.write_text(template.replace("/*DATA*/", packed), encoding="utf-8")
    tmp.replace(page)


if __name__ == "__main__":
    main()
