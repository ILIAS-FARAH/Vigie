# -*- coding: utf-8 -*-
"""
Extraction du dataset temporel et entrainement du modele de somnolence.

Deux etapes independantes :

1) --extract-features
   Parcourt les videos, calibre chaque sujet sur 3 s, calcule les descripteurs
   de src/feature_engineer.py sur une fenetre glissante et ecrit
   data/dataset_features.csv.

   Labellisation :
   - defaut « assistee » : les pseudo-labels sont produits par le moteur
     baseline (regles R4/R7/R8/R10). Cela permet d'entrainer immediatement ;
     REMPLACEZ ces labels par de vraies annotations des que vous en avez.
   - arborescence labellisee : data/videos_labellees/{awake,drowsy,...}/
   - fichier d'intervalles : data/annotations.csv avec colonnes
     video,start_s,end_s,label (label = 0,1,2 ou 3).

2) --train
   Entraine un RandomForest leger dans un Pipeline avec StandardScaler,
   evalue par GroupKFold (groupe = identifiant du sujet),
   sauvegarde les metriques puis models/drowsiness_model.pkl.

Usage rapide :
    python train_model.py --extract-features --train
    python main.py --extract-features --train
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.calibrator import AutoCalibrator
from src.decision_engine import DecisionEngine, MLPostProcessor
from src.scenarios import training_scenarios
from src.detector import DrowsinessDetector, FaceMetrics
from src.feature_engineer import FeatureEngineer
from src.logger_analytics import derive_subject_info, make_meta


# ---------------------------------------------------------------------------
# Extractions
# ---------------------------------------------------------------------------
def _read_metrics_csv(path: Path) -> list[FaceMetrics]:
    """Recharge des mesures deja extraites d'une video (cache diagnostic)."""
    df = pd.read_csv(path)
    metrics: list[FaceMetrics] = []
    for row in df.itertuples(index=False):
        face = bool(int(getattr(row, "face", 0)))
        metrics.append(FaceMetrics(
            detected=face,
            ear=float(getattr(row, "ear", 0.0)),
            mar=float(getattr(row, "mar", 0.0)),
            pitch=float(getattr(row, "pitch", 0.0)),
            yaw=float(getattr(row, "yaw", 0.0)),
            roll=float(getattr(row, "roll", 0.0)),
            head_pose_valid=bool(getattr(row, "pose", face)),
            timestamp_ms=int(getattr(row, "timestamp_ms", 0)),
            ear_left=float(getattr(row, "ear_left", 0.)),
            ear_right=float(getattr(row, "ear_right", 0.)),
        ))
    return metrics


def _read_annotations(path: Optional[Path]) -> dict[str, list[tuple[float, float, int]]]:
    """Charge les intervalles labelles : video,start_s,end_s,label."""
    if path is None or (Path(path) == config.ANNOTATIONS_CSV and not Path(path).is_file()):
        return {}
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    needed = {"video", "start_s", "end_s", "label"}
    if not needed.issubset(df.columns):
        raise ValueError(
            f"Le fichier d'annotations doit contenir les colonnes : {sorted(needed)}"
        )
    result: dict[str, list[tuple[float, float, int]]] = {}
    if df.empty:
        raise ValueError("Aucune annotation disponible")
    for row in df.sort_values("start_s").itertuples(index=False):
        spans = result.setdefault(str(row.video), [])
        start, end = float(row.start_s), float(row.end_s)
        if (not np.isfinite([start, end]).all() or not 0 <= start < end
                or row.label not in config.ML_LABEL_NAMES or (spans and spans[-1][1] > start)):
            raise ValueError(f"Annotation incorrecte ou chevauchement {row}")
        spans.append((start, end, int(row.label)))
    return result


def _label_for_frame(
    *,
    video_name: str,
    time_s: float,
    baseline_level: int,
    folder_label: Optional[int],
    annotations: dict[str, list[tuple[float, float, int]]],
) -> Optional[int]:
    """Choix du label : dossier > intervalles > pseudo-label baseline."""
    if folder_label is not None:
        return int(folder_label)
    for start_s, end_s, label in annotations.get(video_name, []):
        if start_s <= time_s < end_s:
            return int(label)
    if annotations:
        return None  # Absence d'annotation, état inconnu.
    # ------------------------------------------------------------------
    # MODE DE LABELLISATION ASSISTEE (pseudo-labels)
    # Remplacez baseline_level par votre propre verite-terrain si vous avez
    # des annotations frame par frame (ex. lecture d'une video labellisee).
    # ------------------------------------------------------------------
    return int(baseline_level)


def _collect_labeled_videos(
    labeled_dir: Path,
) -> list[tuple[Path, Optional[int]]]:
    """Retourne (video, label) depuis data/videos_labellees/<classe>/."""
    labeled_dir = Path(labeled_dir)
    if not labeled_dir.is_dir():
        return []
    found: list[tuple[Path, Optional[int]]] = []
    for folder in sorted(p for p in labeled_dir.iterdir() if p.is_dir()):
        label = config.LABEL_DIR_MAP.get(folder.name.lower())
        if label is None:
            continue
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in config.VIDEO_EXTENSIONS:
                found.append((path, label))
    return found


def _append_sequence(
    rows: list[dict],
    *,
    metrics_list: list[FaceMetrics],
    fps: float,
    video_path: Path,
    subject: str,
    glasses: str,
    group: str,
    folder_label: Optional[int],
    annotations: dict[str, list[tuple[float, float, int]]],
    max_frames: int,
    stride: int,
    window_size: int,
) -> int:
    """Calibre, calcule les features et ajoute les lignes d'une sequence."""
    calibrator = AutoCalibrator()
    calibration = None
    baseline: Optional[DecisionEngine] = None
    engineer: Optional[FeatureEngineer] = None
    added = 0

    for index, metrics in enumerate(metrics_list):
        if max_frames and index >= max_frames:
            break
        timestamp_ms = int(index * 1000.0 / max(1e-6, fps))

        if not calibrator.is_done:
            calibration = calibrator.update(metrics, timestamp_ms)
            if calibration is not None:
                baseline = DecisionEngine(calibration)
                engineer = FeatureEngineer(
                    ear_reference=calibration.ear_reference,
                    pitch_reference=calibration.pitch_reference,
                    ear_threshold=calibration.ear_threshold,
                    window_size=window_size,
                )

        if baseline is None or engineer is None:
            continue

        output = baseline.update(metrics, timestamp_ms)
        features = engineer.update(metrics, timestamp_ms)
        if features is None:
            continue
        if stride > 1 and index % stride != 0:
            continue

        time_s = timestamp_ms / 1000.0
        label = _label_for_frame(
            video_name=video_path.name,
            time_s=time_s,
            baseline_level=output.level,
            folder_label=folder_label,
            annotations=annotations,
        )
        if label is None:
            continue
        row = {
            "label_source": "dossier" if folder_label is not None else ("annotations" if annotations else "regles"),
            "group": group,
            "subject": subject,
            "glasses": glasses,
            "video": video_path.name,
            "time_s": round(time_s, 3),
            "label": int(label),
        }
        row.update(features)
        rows.append(row)
        added += 1
    return added


def extract_features(
    *,
    videos: Optional[list[Path]] = None,
    output_csv: Path = config.DATASET_CSV,
    metrics_dir: Optional[Path] = None,
    labeled_dir: Optional[Path] = config.LABELED_DIR,
    annotations_csv: Optional[Path] = config.ANNOTATIONS_CSV,
    max_frames: int = 0,
    stride: int = config.WINDOW_STRIDE,
    window_size: int = config.WINDOW_SIZE,
) -> pd.DataFrame:
    """Cree data/dataset_features.csv a partir des videos ou d'un cache metriques."""
    config.ensure_directories()
    output_csv = Path(output_csv)
    annotations = _read_annotations(Path(annotations_csv) if annotations_csv else None)
    rows: list[dict] = []
    sequences = 0

    labeled_videos = _collect_labeled_videos(Path(labeled_dir)) if labeled_dir else []
    if labeled_videos:
        print(f"  Labellisation par dossiers : {len(labeled_videos)} video(s)")
        for path, folder_label in labeled_videos:
            subject, glasses = derive_subject_info(path)
            metrics_list, fps = _load_sequence(path, metrics_dir, max_frames)
            if not metrics_list:
                continue
            added = _append_sequence(
                rows, metrics_list=metrics_list, fps=fps, video_path=path,
                subject=subject, glasses=glasses, group=subject,
                folder_label=folder_label, annotations=annotations,
                max_frames=max_frames, stride=stride, window_size=window_size,
            )
            sequences += 1
            print(f"    {path.name}: {added} fenetres (label fixe {folder_label})")
    else:
        paths = list(videos) if videos else config.list_videos()
        if not paths and metrics_dir is not None and Path(metrics_dir).is_dir():
            cached = sorted(Path(metrics_dir).glob("_metrics_*.csv"))
            if cached:
                print(f"  Cache metriques : {len(cached)} sequence(s) dans {metrics_dir}")
                paths = cached

        for path in paths:
            path = Path(path)
            if path.suffix.lower() == ".csv":
                metrics_list = _read_metrics_csv(path)
                header = pd.read_csv(path, nrows=1).iloc[0]
                fps = float(header.get("fps", config.DEFAULT_FPS))
                path = Path(header.get("video", path.stem.removeprefix("_metrics_") + ".avi"))
            else:
                metrics_list, fps = _load_sequence(path, metrics_dir, max_frames)
            if not metrics_list:
                continue
            subject, glasses = derive_subject_info(path)
            added = _append_sequence(
                rows, metrics_list=metrics_list, fps=fps, video_path=path,
                subject=subject, glasses=glasses, group=subject,
                folder_label=None, annotations=annotations,
                max_frames=max_frames, stride=stride, window_size=window_size,
            )
            sequences += 1
            print(f"    {Path(path).name}: {added} fenetres")

    if not rows:
        raise RuntimeError("Aucune caracteristique extraite. Verifiez les videos et la calibration.")

    df = pd.DataFrame(rows)
    df = df.dropna(subset=list(config.FEATURE_NAMES))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)
    print("  DATASET DE CARACTERISTIQUES TEMPORELLES")
    print("=" * 78)
    print(f"  Sequences       : {sequences}")
    print(f"  Fenetres        : {len(df)}")
    print(f"  Groupes (sujets): {df['group'].nunique()}")
    print(f"  Chemin          : {output_csv}")
    print("  Distribution des labels :")
    for label, count in sorted(df["label"].value_counts().items()):
        name = config.ML_LABEL_NAMES.get(int(label), str(label))
        print(f"    {int(label)} ({name:<11}) : {count}")
    return df


def _load_sequence(path: Path, metrics_dir: Optional[Path], max_frames: int):
    if metrics_dir is not None:
        candidate = Path(metrics_dir) / f"_metrics_{path.stem}.csv"
        if candidate.is_file():
            header = pd.read_csv(candidate, nrows=1).iloc[0]
            if "video" in header and header.video != path.name:
                raise ValueError(f"Vidéo incompatible avec le cache {candidate}")
            fps = header.get("fps", config.DEFAULT_FPS)
            return _read_metrics_csv(candidate), float(fps)
    return _process_video_metrics(path, max_frames)


def _process_video_metrics(
    path: Path, max_frames: int = 0
) -> tuple[list[FaceMetrics], float]:
    """Extrait EAR/MAR/Pitch d'une video avec MediaPipe (chemin complet)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"[ATTENTION] Video illisible : {path}")
        return [], config.DEFAULT_FPS
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or config.DEFAULT_FPS
    detector = DrowsinessDetector()
    metrics_list: list[FaceMetrics] = []
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames and index >= max_frames:
                break
            metrics_list.append(detector.process(frame, int(index * 1000.0 / fps)))
            index += 1
    finally:
        cap.release()
        detector.close()
    return metrics_list, fps


# ---------------------------------------------------------------------------
# Entrainement
# ---------------------------------------------------------------------------
def _make_pipeline(n_classes: int) -> Pipeline:
    if n_classes < 2:
        classifier = DummyClassifier(strategy="most_frequent")
    else:
        classifier = RandomForestClassifier(
            n_estimators=int(config.ML_N_ESTIMATORS),
            max_depth=int(config.ML_MAX_DEPTH),
            min_samples_leaf=int(config.ML_MIN_SAMPLES_LEAF),
            class_weight="balanced_subsample",
            random_state=int(config.ML_RANDOM_STATE),
            n_jobs=-1,
        )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", classifier),
    ])


def _make_cv(groups: np.ndarray):
    count = len(pd.unique(groups))
    if count < 2:
        raise ValueError("Il faut au moins deux sujets pour une validation indépendante.")
    return GroupKFold(n_splits=min(config.ML_CV_SPLITS, count))


def uses_simulations(df):
    # Ne jamais mélanger les annotations externes à des cibles automatiques.
    return ("label_source" in df and df.label_source.notna().all()
            and df.label_source.eq("regles").all() and set(df.label) == {0,1,2,3})


def fold_predictions(df, y, splits, columns, extra=None, smooth=False, tuned=None):
    """Apprentissage et normalisation à l'intérieur des plis, avant le test."""
    predicted = np.empty(len(y), dtype=int)
    displayed = np.empty(len(y), dtype=int) if smooth else None
    for train, test in splits:
        x_train, y_train = df.loc[train, columns], y[train]
        if extra is not None:
            x_train = pd.concat([x_train, extra[0][columns]], ignore_index=True)
            y_train = np.concatenate([y_train, extra[1]])
        pipe = _make_pipeline(len(np.unique(y_train)))
        pipe.fit(x_train, y_train)
        probs = pipe.predict_proba(df.loc[test, columns])
        predicted[test] = pipe.classes_[np.argmax(probs, axis=1)]
        if smooth:
            # Redémarrage du vote et du maintien à chaque nouvelle séquence.
            part = df.loc[test, ["video","time_s"]].assign(pos=np.arange(len(test)))
            for _, clip in part.groupby("video"):
                filt = MLPostProcessor(pipe.classes_, "RF", len(columns))
                if tuned is not None:
                    new_filter = MLPostProcessor(pipe.classes_, "RF-4", len(columns), smoothing=config.ML_PEAK_FILTER)
                for r in clip.sort_values("time_s").itertuples():
                    now = round(r.time_s*1000)
                    displayed[r.Index] = filt.apply_scores(probs[r.pos], now, [])
                    if tuned is not None:
                        tuned[r.Index] = new_filter.apply_scores(probs[r.pos], now, [])
    return predicted, displayed


def train_model(
    dataset_csv: Path = config.DATASET_CSV,
    model_path: Path = config.DROWSINESS_MODEL_PATH,
) -> dict:
    """Entraine, evalue et sauvegarde le modele de somnolence."""
    dataset_csv = Path(dataset_csv)
    if not dataset_csv.is_file():
        raise RuntimeError(
            f"Dataset introuvable : {dataset_csv}\n"
            "Lancez d'abord : python main.py --extract-features"
        )

    df = pd.read_csv(dataset_csv)
    missing = [c for c in config.FEATURE_NAMES + ("label",) if c not in df.columns]
    if missing:
        raise RuntimeError(f"Colonnes manquantes dans le dataset : {missing}")

    X = df[list(config.FEATURE_NAMES)].astype(float)
    y = df["label"].astype(int).to_numpy()
    if "subject" not in df or df["subject"].isna().any():
        raise ValueError("Identifiant de sujet manquant")
    groups = df["subject"].astype(str).to_numpy()
    classes = sorted(int(c) for c in np.unique(y))
    n_classes = len(classes)
    cv = _make_cv(groups)
    cv_name = "GroupKFold par sujet"
    splits = list(cv.split(X, y, groups))
    predictions = df[["video", "subject", "time_s", "label"]].copy()
    short = X.drop(columns=[c for c in X if c.endswith(("_run_s", "_peak_6s"))])
    initial = cross_val_predict(_make_pipeline(n_classes), short, y, cv=splits)
    predictions["court"] = initial
    before, before_live = fold_predictions(df, y, splits, list(X.columns), smooth=True)
    predictions["memoire"] = before
    predictions["avant_lisse"] = before_live
    extra = None
    feature_names = list(X.columns)
    if uses_simulations(df):
        print("  Scenarios synthetiques reserves a l'entrainement", flush=True)
        extra = training_scenarios()
        predictions["augmente_27"], _ = fold_predictions(df, y, splits, feature_names, extra)
        durations = [c for c in X if c.endswith(("_run_s", "_peak_6s"))]
        predictions["augmente_7"], _ = fold_predictions(df, y, splits, durations, extra)
        feature_names = [c for c in X if c.endswith("_peak_6s")]
        after_live = np.empty_like(y)
        y_pred, same_filter = fold_predictions(df, y, splits, feature_names, extra, smooth=True, tuned=after_live)
        predictions["apres_filtre_initial"] = same_filter
    else:
        y_pred, after_live = before, before_live
    predictions["apres"] = y_pred
    predictions["apres_lisse"] = after_live
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(config.RESULTS_DIR / "predictions_hors_sujet.csv", index=False)
    accuracy = float(accuracy_score(y, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, y_pred, labels=classes, average=None, zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y, y_pred, labels=classes, average="weighted", zero_division=0
    )

    # Re-entrainement sur l'ensemble du dataset pour le modele sauvegarde.
    final_model = _make_pipeline(n_classes)
    fit_X, fit_y = X[feature_names], y
    if extra is not None:
        fit_X = pd.concat([fit_X, extra[0][feature_names]], ignore_index=True)
        fit_y = np.concatenate([y, extra[1]])
    final_model.fit(fit_X, fit_y)

    matrix = confusion_matrix(y, y_pred, labels=classes)
    report_dict = classification_report(
        y, y_pred, labels=classes,
        target_names=[config.ML_LABEL_NAMES.get(c, str(c)) for c in classes],
        output_dict=True, zero_division=0,
    )

    if hasattr(final_model.named_steps["clf"], "feature_importances_"):
        importances = np.asarray(
            final_model.named_steps["clf"].feature_importances_, dtype=float
        )
    else:
        importances = np.ones(len(feature_names), dtype=float) / len(feature_names)
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False)

    metrics = {
        "entrained_le": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset_csv),
        "n_samples": int(len(df)),
        "n_groups": int(pd.unique(groups).size),
        "n_features": len(feature_names),
        "features": feature_names,
        "smoothing": config.ML_PEAK_FILTER if extra else None,
        "synthetic_training": {str(k):int(v) for k,v in zip(*np.unique(extra[1],return_counts=True))} if extra else {},
        "accuracy_avant": float(accuracy_score(y, before)),
        "f1_macro_avant": float(precision_recall_fscore_support(
            y, before, labels=classes, average="macro", zero_division=0)[2]),
        "cv": cv_name,
        "label_sources": df["label_source"].value_counts().to_dict() if "label_source" in df else {"inconnue": len(df)},
        "f1_macro": report_dict["macro avg"]["f1-score"],
        "f1_macro_court": float(precision_recall_fscore_support(
            y, initial, labels=classes, average="macro", zero_division=0)[2]),
        "accuracy_court": float(accuracy_score(y, initial)),
        "classes": classes,
        "accuracy": accuracy,
        "precision_weighted": float(weighted[0]),
        "recall_weighted": float(weighted[1]),
        "f1_weighted": float(weighted[2]),
        "per_class": {
            str(c): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": matrix.tolist(),
        "classification_report": report_dict,
    }

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.ML_METRICS_JSON.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    importance_df.to_csv(config.FEATURE_IMPORTANCE_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(
        config.ML_CONFUSION_CSV, encoding="utf-8-sig"
    )

    bundle = {
        "pipeline": final_model,
        "feature_names": feature_names,
        "model_name": "RF-4" if extra else type(final_model.named_steps["clf"]).__name__,
        "classes": [int(c) for c in final_model.classes_],
        "label_names": config.ML_LABEL_NAMES,
        "smoothing": config.ML_PEAK_FILTER if extra else None,
        "metrics": metrics,
    }
    joblib.dump(bundle, model_path)

    print("\n" + "=" * 78)
    print("  ENTRAINEMENT DU MODELE DE SOMNOLENCE")
    print("=" * 78)
    print(f"  Dataset          : {dataset_csv} ({len(df)} fenetres)")
    print(f"  Validation       : {cv_name} ({pd.unique(groups).size} groupes)")
    print(f"  Modele           : {bundle['model_name']} + StandardScaler")
    print(f"  Origine des cibles : {metrics['label_sources']}")
    print(f"  Accuracy         : {accuracy:.3f}")
    print(f"  Precision        : {metrics['precision_weighted']:.3f}")
    print(f"  Recall           : {metrics['recall_weighted']:.3f}")
    print(f"  F1-score         : {metrics['f1_weighted']:.3f}")
    print("  Matrice de confusion (lignes = vrai, colonnes = predit) :")
    print(pd.DataFrame(matrix, index=classes, columns=classes).to_string())
    print("  Importance des variables (top 10) :")
    print(importance_df.head(10).to_string(index=False))
    print(f"\n  Modele sauvegarde : {model_path}")
    print(f"  Metiques          : {config.ML_METRICS_JSON}")
    print(f"  Importances       : {config.FEATURE_IMPORTANCE_CSV}")
    return metrics


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-features", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--videos", nargs="*", default=None)
    parser.add_argument("--metrics-dir", type=Path, default=None,
                        help="Dossier de caches _metrics_*.csv (extraction rapide).")
    parser.add_argument("--labels-dir", type=Path, default=config.LABELED_DIR)
    parser.add_argument("--annotations", type=Path, default=config.ANNOTATIONS_CSV)
    parser.add_argument("--output", type=Path, default=config.DATASET_CSV)
    parser.add_argument("--model", type=Path, default=config.DROWSINESS_MODEL_PATH)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--stride", type=int, default=config.WINDOW_STRIDE)
    parser.add_argument("--window-size", type=int, default=config.WINDOW_SIZE)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    config.ensure_directories()
    extract = args.extract_features or not args.train
    try:
        if extract:
            videos = [Path(v) for v in args.videos] if args.videos else None
            extract_features(
                videos=videos,
                output_csv=args.output,
                metrics_dir=args.metrics_dir,
                labeled_dir=args.labels_dir,
                annotations_csv=args.annotations,
                max_frames=args.max_frames,
                stride=args.stride,
                window_size=args.window_size,
            )
        if args.train or not extract:
            train_model(args.output, args.model)
    except Exception as exc:
        print(f"[ERREUR] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
