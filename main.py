# -*- coding: utf-8 -*-
"""
Point d'entree principal du projet PFA.

Modes disponibles :
    python main.py --mode webcam
    python main.py --mode video --source videos_brutes/Sujet1_Homme_SansLunettes.avi --show
    python main.py --mode baseline
    python main.py --mode ml
    python main.py --mode compare --source videos_brutes/Sujet1_Homme_SansLunettes.avi

Le mode batch (baseline) traite automatiquement les 4 videos de
data/videos_brutes/ et genere les videos annotees, les courbes EAR et le
tableau comparatif Task 2.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

# Doit etre defini avant l'import de MediaPipe.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

import config
from src.alert_manager import AlertManager
from src.calibrator import AutoCalibrator, CalibrationResult
from src.decision_engine import (
    DecisionEngine,
    EngineOutput,
    MLDecisionEngine,
    load_drowsiness_model,
)
from src.detector import DrowsinessDetector, FaceMetrics, ensure_face_landmarker_model
from src.logger_analytics import (
    AnalyticsRecorder,
    EventLogger,
    build_report,
    generate_ear_plot,
    make_meta,
    print_report,
    save_baseline_ml_comparison,
    save_comparison_table,
    save_text_report,
)


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------
@dataclass
class ProcessResult:
    report: Optional[dict]
    aborted: bool = False
    annotated_path: Optional[Path] = None
    plot_path: Optional[Path] = None
    report_path: Optional[Path] = None
    strategy: str = "baseline"
    recorder_df: Optional[object] = None


def _make_live_meta(session_id: str) -> dict:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "path": "webcam:0",
        "video_name": f"Webcam {session_id}",
        "stem": f"webcam_{session_id}",
        "subject": "Webcam",
        "glasses": "-",
        "fps": 0.0,
        "width": 0,
        "height": 0,
        "total_frames": 0,
        "duration_s": 0.0,
        "session_id": session_id,
        "started_at": now,
    }


def _make_engine(strategy: str, calibration: CalibrationResult):
    """Fabrique le moteur baseline ou ML apres la calibration."""
    if strategy == "ml":
        return MLDecisionEngine(calibration)
    return DecisionEngine(calibration)


def _strategy_suffix(strategy: str) -> str:
    """Evite d'ecraser les livrables baseline quand on teste le mode ML."""
    return "_ml" if strategy == "ml" else ""


# ---------------------------------------------------------------------------
# Traitement d'une source (fichier ou webcam)
# ---------------------------------------------------------------------------
def process_source(
    source: Union[str, int],
    args: argparse.Namespace,
    event_logger: EventLogger,
    session_id: str,
    *,
    show: bool,
    save_video: bool,
    save_plot: bool,
    sound_enabled: bool,
    strategy: str = "baseline",
) -> ProcessResult:
    strategy = "ml" if strategy == "ml" else "baseline"
    is_live = isinstance(source, int)
    source_label = f"Webcam {source}" if is_live else Path(str(source)).name
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir la source video : {source}")
        return ProcessResult(report=None, aborted=True)

    # Proprietes de la source
    if is_live:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        source_fps = float(cap.get(cv2.CAP_PROP_FPS)) or config.DEFAULT_FPS
        total_frames = 0
        meta = _make_live_meta(session_id)
        meta.update({"width": width, "height": height, "fps": source_fps})
    else:
        source_fps = float(cap.get(cv2.CAP_PROP_FPS)) or config.DEFAULT_FPS
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        meta = make_meta(
            str(source),
            fps=source_fps,
            width=width,
            height=height,
            total_frames=total_frames,
            session_id=session_id,
        )

    if is_live:
        meta["fps"] = source_fps

    display_name = config.WINDOW_NAME + " - " + source_label
    if show:
        cv2.namedWindow(display_name, cv2.WINDOW_NORMAL)

    suffix = _strategy_suffix(strategy)
    writer: Optional[cv2.VideoWriter] = None
    annotated_path: Optional[Path] = None
    if save_video and not is_live:
        annotated_path = config.RESULTS_DIR / f"{meta['stem']}{suffix}_annotee.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(annotated_path), fourcc, max(1.0, source_fps), (width, height)
        )
        if not writer.isOpened():
            print(f"[ATTENTION] Impossible de creer la video annotee : {annotated_path}")
            writer = None

    detector = DrowsinessDetector()
    calibrator = AutoCalibrator(webcam=is_live and strategy == "baseline")
    engine: Optional[DecisionEngine] = None
    calibration: Optional[CalibrationResult] = None
    alert = AlertManager(sound_enabled=sound_enabled)
    recorder = AnalyticsRecorder()

    event_logger.log_system(
        "DEBUT_ANALYSE",
        f"Debut de l'analyse ({'webcam' if is_live else 'fichier video'})",
        meta,
        0.0,
    )

    processed_frames = 0
    aborted = False
    last_metrics: Optional[FaceMetrics] = None
    last_output: Optional[EngineOutput] = None
    last_timestamp_ms = 0
    processing_start = time.perf_counter()
    playback_start = processing_start
    fps_smoothed = 0.0
    calibration_announced = False

    if save_video and not is_live:
        print(f"  Video annotee    : {annotated_path}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if is_live:
                if config.MIRROR_WEBCAM:
                    frame = cv2.flip(frame, 1)
                timestamp_ms = int((time.perf_counter() - playback_start) * 1000)
            else:
                timestamp_ms = int(processed_frames * 1000.0 / max(1e-6, source_fps))

            last_timestamp_ms = timestamp_ms
            metrics = detector.process(frame, timestamp_ms)
            last_metrics = metrics

            # ------------------- Calibration (R9) -------------------
            if not calibrator.is_done:
                calibration = calibrator.update(metrics, timestamp_ms)
                if calibration is not None:
                    engine = _make_engine(strategy, calibration)
                    alert.set_ear_threshold(calibration.ear_threshold)
                    alert.update_level(0)
                    calibration_announced = True
                    fallback = " [valeurs par defaut]" if calibration.used_fallback else ""
                    print(
                        f"  [Calibration] EAR ref={calibration.ear_reference:.3f} | "
                        f"seuil={calibration.ear_threshold:.3f} | "
                        f"pitch ref={calibration.pitch_reference:+.1f} deg{fallback}"
                    )
                    event_logger.log_system(
                        "CALIBRATION_TERMINEE",
                        (
                            f"AUTO: EAR_ref={calibration.ear_reference:.4f}, "
                            f"seuil={calibration.ear_threshold:.4f}, "
                            f"pitch_ref={calibration.pitch_reference:.2f}, "
                            f"echantillons={calibration.samples_ear}"
                        ),
                        meta,
                        timestamp_ms / 1000.0,
                    )
                else:
                    calibration = None

            # ------------------- Decisions / alertes -------------------
            if engine is not None:
                output = engine.update(metrics, timestamp_ms)
                last_output = output
                alert.update_level(output.level)
                for event in output.events:
                    event_logger.log(event, meta, timestamp_ms / 1000.0)
                    if event.kind.startswith(("ALERTE_", "RETOUR_", "DESESCALADE_")):
                        print(
                            f"  [{timestamp_ms/1000:7.2f} s] "
                            f"{event.kind:<22} {event.message}"
                        )
            else:
                output = None
                alert.update_level(0)

            # ------------------- Collecte Task 2 -------------------
            recorder.add(
                timestamp_ms=timestamp_ms,
                metrics=metrics,
                output=output,
                calibrated=calibrator.is_done,
                threshold=calibration.ear_threshold if calibration else None,
                calibration_progress=calibrator.progress(timestamp_ms),
            )

            # ------------------- HUD / sauvegarde -------------------
            if show or writer is not None:
                annotated = frame.copy()
                detector.draw_landmarks(annotated, metrics)
                alert.draw(
                    annotated,
                    metrics=metrics,
                    output=output,
                    calibrator=calibrator,
                    stats=engine.stats if engine is not None else None,
                    fps=fps_smoothed,
                    source_label=source_label,
                    elapsed_s=timestamp_ms / 1000.0,
                    show_help=show,
                    calibration=calibration,
                )
            else:
                annotated = frame

            if writer is not None:
                writer.write(annotated)

            if show:
                cv2.imshow(display_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    aborted = True
                    break
                if key == ord("r"):
                    calibrator.reset()
                    engine = None
                    calibration = None
                    calibration_announced = False
                    alert.update_level(0)
                    print("  [Info] Recalibration demandee.")
                    event_logger.log_system(
                        "RECALIBRATION",
                        "Recalibration manuelle demandee par l'utilisateur",
                        meta,
                        timestamp_ms / 1000.0,
                    )

            # FPS de traitement
            processed_frames += 1
            elapsed_proc = time.perf_counter() - processing_start
            if elapsed_proc > 0:
                instantaneous = processed_frames / elapsed_proc
                fps_smoothed = (
                    instantaneous if fps_smoothed <= 0
                    else 0.90 * fps_smoothed + 0.10 * instantaneous
                )

            # Lecture d'un fichier au rythme reel lorsqu'on l'affiche
            if show and not is_live and not args.fast:
                target_time = processed_frames / max(1e-6, source_fps)
                elapsed_playback = time.perf_counter() - playback_start
                delay = target_time - elapsed_playback
                if delay > 0:
                    time.sleep(min(delay, 0.1))

            if args.max_frames and processed_frames >= args.max_frames:
                print(f"  [Info] Limite --max-frames atteinte ({args.max_frames}).")
                break

    except KeyboardInterrupt:
        aborted = True
        print("\n  [Info] Interruption clavier (Ctrl+C).")
    finally:
        # Cloture des episodes ouverts
        if engine is not None:
            try:
                for event in engine.finalize(last_timestamp_ms):
                    event_logger.log(event, meta, last_timestamp_ms / 1000.0)
                    print(
                        f"  [{last_timestamp_ms/1000:7.2f} s] "
                        f"{event.kind:<22} {event.message}"
                    )
            except Exception as exc:
                print(f"  [ATTENTION] Finalisation du moteur : {exc}")

        cap.release()
        if writer is not None:
            writer.release()
        detector.close()
        alert.close()
        if show:
            cv2.destroyWindow(display_name)

    processing_elapsed = max(1e-6, time.perf_counter() - processing_start)
    processing_fps = processed_frames / processing_elapsed
    if is_live:
        meta["duration_s"] = time.perf_counter() - playback_start
        meta["total_frames"] = processed_frames
    else:
        # Conserve la duree totale de la video ; la duree reellement analysee
        # est calculee separement dans le rapport (dernier timestamp).
        meta.setdefault("total_frames", processed_frames)

    df = recorder.to_dataframe()
    analyzed_end_s = float(df["t_s"].iloc[-1]) if not df.empty else 0.0
    report = build_report(
        meta=meta,
        df=df,
        calibration=calibration,
        engine=engine,
        processing_fps=processing_fps,
        aborted=aborted,
    )
    text = print_report(report)

    report_path = (
        config.RESULTS_DIR
        / f"rapport_{meta['stem']}{_strategy_suffix(strategy)}.txt"
    )
    save_text_report(text, report_path)

    plot_path: Optional[Path] = None
    if save_plot and not df.empty:
        plot_path = (
            config.RESULTS_DIR
            / f"{meta['stem']}{_strategy_suffix(strategy)}_courbe_ear.png"
        )
        try:
            generate_ear_plot(
                df, meta, calibration,
                engine.stats if engine is not None else None,
                plot_path,
            )
        except Exception as exc:
            print(f"[ATTENTION] Generation du graphique impossible : {exc}")
            plot_path = None

    event_logger.log_system(
        "FIN_ANALYSE",
        f"Fin de l'analyse ({'interrompue' if aborted else 'terminee'})",
        meta,
        analyzed_end_s,
    )

    print("\n  Livrables :")
    print(f"    Rapport texte    : {report_path}")
    if plot_path:
        print(f"    Courbe EAR (PNG) : {plot_path}")
    if annotated_path and annotated_path.exists():
        print(f"    Video annotee    : {annotated_path}")
    print(f"    Journal CSV      : {config.EVENTS_CSV}")

    return ProcessResult(
        report=report,
        aborted=aborted,
        annotated_path=annotated_path,
        plot_path=plot_path,
        report_path=report_path,
        strategy=strategy,
        recorder_df=df,
    )


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def run_single_video(
    source: Path, args: argparse.Namespace, event_logger: EventLogger, session_id: str
) -> ProcessResult:
    if not source.is_file():
        print(f"[ERREUR] Fichier introuvable : {source}")
        return ProcessResult(report=None, aborted=True)
    print(f"\n=== Analyse video : {source.name} ===")
    return process_source(
        str(source),
        args,
        event_logger,
        session_id,
        show=args.show,
        save_video=not args.no_video,
        save_plot=not args.no_plot,
        sound_enabled=not args.no_sound and args.show,
        strategy=args.strategy,
    )


def run_batch(
    paths: list[Path], args: argparse.Namespace, event_logger: EventLogger, session_id: str
) -> list[dict]:
    print("=" * 78)
    print("  MODE BATCH - TRAITEMENT DES 4 VIDEOS + TABLEAU COMPARATIF")
    print("=" * 78)
    reports: list[dict] = []
    for index, path in enumerate(paths, start=1):
        print(f"\n[{index}/{len(paths)}] {path.name}")
        result = process_source(
            str(path),
            args,
            event_logger,
            session_id,
            show=args.show,
            save_video=not args.no_video,
            save_plot=not args.no_plot,
            sound_enabled=not args.no_sound and args.show,
            strategy=args.strategy,
        )
        if result.report is not None:
            reports.append(result.report)
        if result.aborted:
            print("\n[Info] Traitement du lot interrompu par l'utilisateur.")
            break

    if reports:
        if args.strategy == "baseline":
            save_comparison_table(reports)
        print("\n  Livrables du lot :")
        print(f"    Tableau CSV      : {config.COMPARISON_CSV}")
        print(f"    Synthese CSV     : {config.COMPARISON_SYNTHESIS_CSV}")
        print(f"    Tableau PNG      : {config.RESULTS_DIR / 'tableau_comparatif.png'}")
        print(f"    Journal CSV      : {config.EVENTS_CSV}")
    else:
        print("[ATTENTION] Aucun rapport n'a pu etre genere.")
    return reports


def run_webcam(
    args: argparse.Namespace, event_logger: EventLogger, session_id: str
) -> ProcessResult:
    print("\n=== Mode webcam (index 0) ===")
    print("  Gardez les yeux ouverts et la tete droite pendant la calibration (3 s).")
    print("  Q = quitter, R = recalibrer.")
    return process_source(
        int(args.camera),
        args,
        event_logger,
        session_id,
        show=True,
        save_video=False,
        save_plot=not args.no_plot,
        sound_enabled=not args.no_sound,
        strategy=args.strategy,
    )


# ---------------------------------------------------------------------------
# Modes compare
# ---------------------------------------------------------------------------
def run_compare(
    source: Path,
    args: argparse.Namespace,
    event_logger: EventLogger,
    session_id: str,
) -> list[ProcessResult]:
    """
    Execute the same video twice : baseline then ML, and write the comparison.

    This mode is intended for offline validation (Task 2 / compare deliverables).
    """
    source = Path(source)
    if not source.is_file():
        print(f"[ERREUR] Fichier introuvable pour le compare : {source}")
        return []

    baseline_logger = EventLogger(strategy="baseline")
    ml_logger = EventLogger(strategy="ml")
    baseline_result = process_source(
        str(source), args, baseline_logger, session_id,
        show=False,
        save_video=not args.no_video,
        save_plot=not args.no_plot,
        sound_enabled=False,
        strategy="baseline",
    )
    ml_result = process_source(
        str(source), args, ml_logger, session_id,
        show=False,
        save_video=False,
        save_plot=not args.no_plot,
        sound_enabled=False,
        strategy="ml",
    )

    results = [baseline_result, ml_result]
    if baseline_result.report is not None and ml_result.report is not None:
        save_baseline_ml_comparison(
            baseline_result.report,
            ml_result.report,
            baseline_result.recorder_df,
            ml_result.recorder_df,
        )
    return results


def run_compare_batch(
    paths: list[Path],
    args: argparse.Namespace,
    event_logger: EventLogger,
    session_id: str,
) -> list[dict]:
    print("=" * 78)
    print("  MODE COMPARE - BASELINE vs ML SUR LES VIDEOS")
    print("=" * 78)
    reports: list[dict] = []
    for index, path in enumerate(paths, start=1):
        print(f"\n[{index}/{len(paths)}] {path.name}")
        compare_args = argparse.Namespace(**vars(args))
        compare_args.source = str(path)
        compare_args.show = False
        compare_args.mode = "compare"
        compare_args.strategy = None
        results = run_compare(
            Path(path), compare_args, EventLogger(), session_id
        )
        for result in results:
            if result.report is not None:
                reports.append(result.report)
    return reports


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "PFA - Detection de la somnolence du conducteur en temps reel "
            "avec alertes progressives."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemples :\n"
            "  python main.py --mode webcam\n"
            "  python main.py --mode video --source videos_brutes/Sujet1_Homme_SansLunettes.avi --show\n"
            "  python main.py --mode baseline\n"
            "  python main.py --mode ml\n"
            "  python main.py --mode compare --source videos_brutes/Sujet1_Homme_SansLunettes.avi\n"
        ),
    )
    parser.add_argument(
        "--mode", choices=("baseline", "ml", "compare", "webcam", "video", "batch"),
        default="baseline",
        help=(
            "Mode d'execution (defaut : baseline). Alias legacy acceptes : "
            "webcam, video, batch."
        ),
    )
    parser.add_argument(
        "--strategy", choices=("baseline", "ml"), default=None,
        help="Strategie explicite (baseline ou ml) ; surcharge --mode.",
    )
    parser.add_argument(
        "--extract-features", action="store_true",
        help="Extrait les caracteristiques temporelles vers data/dataset_features.csv.",
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Entrainne le modele de somnolence puis sauvegarde models/drowsiness_model.pkl.",
    )
    parser.add_argument(
        "--run-after-training", action="store_true",
        help="Apres --train, continue automatiquement l'analyse (mode source ou batch).",
    )
    parser.add_argument(
        "--metrics-dir", type=Path, default=None,
        help="Dossier de caches _metrics_*.csv pour accélérer l'extraction.",
    )
    parser.add_argument(
        "--labels-dir", type=Path, default=config.LABELED_DIR,
        help="Dossier labellise avec awake/ et drowsy/ par classe.",
    )
    parser.add_argument(
        "--annotations", type=Path, default=config.ANNOTATIONS_CSV,
        help="Fichier d'intervalles : video,start_s,end_s,label.",
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Chemin de la video (mode video) ou index de webcam ('0').",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Affiche la fenetre OpenCV en direct (Q pour quitter, R pour recalibrer).",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Ne pas caler l'affichage sur le rythme reel de la video.",
    )
    parser.add_argument(
        "--no-sound", action="store_true",
        help="Desactive les alertes sonores.",
    )
    parser.add_argument(
        "--no-video", action="store_true",
        help="Ne pas sauvegarder la video annotee.",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Ne pas generer les courbes PNG.",
    )
    parser.add_argument(
        "--max-frames", type=int, default=config.MAX_FRAMES_DEFAULT,
        help="Limite le nombre de frames par video (0 = illimite, utile pour tester).",
    )
    parser.add_argument(
        "--camera", type=int, default=config.WEBCAM_INDEX,
        help="Index de la webcam (defaut : 0).",
    )
    parser.add_argument(
        "--videos", nargs="*", default=None,
        help="Liste de videos pour le mode batch (defaut : videos_brutes/*).",
    )
    return parser.parse_args(argv)


def _resolve_batch_paths(args: argparse.Namespace) -> list[Path]:
    if args.videos:
        resolved: list[Path] = []
        for item in args.videos:
            path = Path(item)
            if not path.is_absolute() and not path.exists():
                for folder in (config.DATA_VIDEOS_DIR, config.VIDEOS_DIR):
                    candidate = folder / item
                    if candidate.exists():
                        path = candidate
                        break
            resolved.append(path)
        return resolved
    return config.list_videos()


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    config.ensure_directories()
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    strategy = args.strategy or {
        "webcam": "baseline",
        "video": "baseline",
        "batch": "baseline",
        "baseline": "baseline",
        "ml": "ml",
        "compare": "compare",
    }.get(args.mode, "baseline")

    # Entrainement / extraction du dataset (options CLI de l'architecture hybride).
    if args.extract_features or args.train:
        from train_model import extract_features, train_model

        if args.extract_features:
            extract_features(
                videos=[Path(v) for v in args.videos] if args.videos else None,
                output_csv=config.DATASET_CSV,
                metrics_dir=args.metrics_dir,
                labeled_dir=args.labels_dir,
                annotations_csv=args.annotations,
                max_frames=args.max_frames,
                stride=config.WINDOW_STRIDE,
                window_size=config.WINDOW_SIZE,
            )
        if args.train:
            train_model(config.DATASET_CSV, config.DROWSINESS_MODEL_PATH)
        if not args.run_after_training:
            return 0

    try:
        model_path = ensure_face_landmarker_model()
        print(f"[Info] Modele MediaPipe : {model_path}")
    except Exception as exc:
        print(f"[ERREUR] {exc}")
        return 1

    if strategy in ("ml", "compare"):
        try:
            ml_bundle = load_drowsiness_model()
            print(
                f"[Info] Modele ML : {config.DROWSINESS_MODEL_PATH} "
                f"({ml_bundle['model_name']}, {len(ml_bundle['feature_names'])} features)"
            )
        except Exception as exc:
            print(f"[ERREUR] Modele ML indisponible : {exc}")
            print("Entrainez-le avec : python main.py --extract-features --train")
            return 1

    args.strategy = strategy
    event_logger = EventLogger(strategy=strategy)

    print("=" * 78)
    print("  PFA - DETECTION DE LA SOMNOLENCE DU CONDUCTEUR")
    print("  Alertes progressives 3 niveaux - CPU uniquement - MediaPipe Face Mesh")
    print("=" * 78)
    print(f"  Session : {session_id}")
    print(f"  Mode    : {args.mode}")
    print(f"  Strategy: {strategy.upper()}")
    print(f"  Sorties : {config.RESULTS_DIR}")

    # Mode video avec une source numerique -> webcam
    source_value = args.source
    if (
        args.mode == "video"
        and source_value is not None
        and source_value.strip().isdigit()
    ):
        if source_value.strip() in ("0", "1", "2", "3"):
            args.mode = "webcam"
            args.camera = int(source_value)

    source_path: Optional[Path] = None
    if source_value is not None and source_value.strip().isdigit():
        source_path = int(source_value)
    elif source_value is not None:
        source_path = Path(source_value)

    try:
        if strategy == "compare":
            source_value = source_path
            source_file = (
                None if source_value is None or isinstance(source_value, int)
                else Path(source_value)
            )
            if source_file is None or not source_file.is_file():
                print("[ERREUR] Le mode compare necessite --source vers une video.")
                return 2
            reports = run_compare(source_file, args, event_logger, session_id)
            return 0 if reports else 1

        if args.mode == "webcam" or source_path == 0 or (
            args.mode == "video" and source_path == 0
        ):
            result = run_webcam(args, event_logger, session_id)
            return 0 if result.report is not None else 1

        if args.mode == "video" or source_path is not None:
            source = source_path
            if source is None:
                print("Le mode video exige --source fichier.avi")
                return 2
            if source == 0 or str(source).isdigit():
                source = 0
            if source != 0 and not source.is_file():
                print(f"[ERREUR] Fichier introuvable : {source}")
                return 2
            result = run_single_video(source, args, event_logger, session_id)
            return 0 if result.report is not None else 1

        # batch / compare / baseline sans source
        paths = _resolve_batch_paths(args)
        if not paths:
            print(f"[ERREUR] Aucune video trouvee dans {config.VIDEOS_DIR}.")
            print("Placez les 4 fichiers .avi dans videos_brutes/.")
            return 2
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            print("[ERREUR] Fichiers introuvables :")
            for item in missing:
                print(f"  - {item}")
            return 2

        if strategy == "compare":
            reports = run_compare_batch(paths, args, event_logger, session_id)
            return 0 if reports else 1
        reports = run_batch(paths, args, event_logger, session_id)
        return 0 if reports else 1

    except KeyboardInterrupt:
        print("\n[Info] Arret demande par l'utilisateur.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
