"""Rejoue les mesures, audite les prédictions hors sujet et génère le rapport."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

import config
from collecte import CACHE
from src.calibrator import AutoCalibrator
from src.comparaison_n2 import compare
from src.decision_engine import DecisionEngine
from src.logger_analytics import derive_subject_info
from train_model import _read_metrics_csv, _read_annotations, _label_for_frame

OUT = config.BASE_DIR / "evaluation"
RATIOS = (.65, .70, .74, .78, .82, .86, .90)


def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    return frame


def replay(path):
    raw = pd.read_csv(path)
    video = raw.video.iloc[0]
    subject, glasses = derive_subject_info(video)
    fps = raw.fps.iloc[0]
    series = _read_metrics_csv(path)
    cal = AutoCalibrator()
    for start, m in enumerate(series):
        ref = cal.update(m, m.timestamp_ms)
        if ref:
            break
    if not ref:
        raise ValueError(f"Calibration inachevée pour {video}")
    sweep, trace, events = [], [], []
    for ratio in sorted(set(RATIOS + (config.EAR_CLOSED_RATIO,))):
        threshold = np.clip(ref.ear_reference * ratio, config.EAR_THRESHOLD_MIN, config.EAR_THRESHOLD_MAX)
        engine = DecisionEngine(replace(ref, ear_threshold=threshold))
        for m in series[start:]:
            o = engine.update(m, m.timestamp_ms)
            if ratio == config.EAR_CLOSED_RATIO:
                trace.append(dict(video=video, t_s=m.timestamp_ms/1000, face=int(m.detected),
                                  ear=m.ear if m.detected else np.nan, seuil=threshold,
                                  mar=m.mar if m.detected else np.nan,
                                  chute=o.pitch_delta if m.head_pose_valid else np.nan,
                                  fermeture_30s=o.closure_ratio, suivi_30s=o.coverage,
                                  niveau=o.level, motif=o.reason if m.detected else "Signal indisponible"))
        engine.finalize(series[-1].timestamp_ms)
        st = engine.stats
        long = st.prolonged_closures + st.critical_closures
        sweep.append(dict(video=video, ratio=ratio, seuil=threshold, clignements=len(st.normal_blinks),
                          lents=len(st.slow_blinks), longues=len(long), alertes3=st.alert_entries[3]))
        if ratio != config.EAR_CLOSED_RATIO:
            continue
        for name, episodes in (("clignement", st.normal_blinks), ("lent", st.slow_blinks),
                               ("longue", long), ("baillement", st.yawns), ("hochement", st.nods)):
            for e in episodes:
                events.append(dict(video=video, type=name, debut_s=e.start_ms/1000, fin_s=e.end_ms/1000,
                                   duree_ms=e.duration_ms, extremum=e.peak, niveau=e.level))
        valid = raw[(raw.face == 1) & (raw.timestamp_ms >= ref.end_ms)]
        def median_peak(episodes):
            return np.median([e.peak for e in episodes]) if episodes else np.nan
        summary = dict(video=video, sujet=subject, lunettes=glasses, images=len(raw), duree_s=len(raw)/fps,
                       suivi=raw.face.mean(), ref=ref.ear_reference, seuil=threshold, secours=ref.used_fallback,
                       ear_ouvert=valid.loc[valid.ear >= threshold, "ear"].mean(),
                       ear_clignement=median_peak(st.normal_blinks), ear_longue=median_peak(long),
                       sous_seuil=(valid.ear < threshold).mean(), clignements=len(st.normal_blinks),
                       clign_ms=st.mean_normal_blink_ms if st.normal_blinks else np.nan,
                       clign_min=len(st.normal_blinks)*60*fps/len(valid) if len(valid) else np.nan,
                       longues=len(long), baillements=len(st.yawns), hochements=len(st.nods),
                       alerte1=st.alert_entries[1], alerte2=st.alert_entries[2], alerte3=st.alert_entries[3],
                       **{f"secondes_n{k}": n/fps for k,n in st.level_frames.items()})
    return summary, trace, events, sweep


def robustness(summary):
    trials = pd.concat([pd.read_csv(CACHE / f"essais_{p.stem}.csv") for p in config.list_videos()])
    ref = trials[trials.condition == "original"][["video","timestamp_ms","ear"]]
    trials = trials.merge(ref.rename(columns={"ear":"initial"}), on=["video","timestamp_ms"], validate="m:1")
    trials = trials.merge(summary[["video","seuil","lunettes"]], on="video", validate="m:1")
    trials["erreur"] = (trials.ear - trials.initial).abs()
    trials["bascule"] = ((trials.ear < trials.seuil) != (trials.initial < trials.seuil)).where(trials.erreur.notna())
    save(trials, "essais_apparies")
    return save(trials.groupby(["condition","lunettes"]).agg(
        n=("face","size"), localises=("located","sum"), retenus=("face","sum"),
        paires=("erreur","count"), ecart_abs=("erreur","mean"),
        changement=("bascule","mean")).reset_index(), "robustesse")


def independent(trace):
    annotations = _read_annotations(config.ANNOTATIONS_CSV)
    if not annotations:
        return None
    labels = [_label_for_frame(video_name=r.video, time_s=r.t_s, annotations=annotations,
                               folder_label=None, baseline_level=0) for r in trace.itertuples()]
    observed = trace.assign(label=labels).dropna(subset=["label"])
    known = observed[observed.face == 1]
    if known.empty:
        raise ValueError("Aucune annotation exploitable après calibration")
    y = known.label.astype(int)
    return dict(images_annotees=len(observed), images_suivies=len(known),
                regles=classification_report(y, known.niveau, labels=[0,1,2,3], output_dict=True, zero_division=0),
                matrice=confusion_matrix(y, known.niveau, labels=[0,1,2,3]).tolist())


def main():
    OUT.mkdir(exist_ok=True)
    rows = [replay(CACHE / f"_metrics_{video.stem}.csv") for video in config.list_videos()]
    summary = save(pd.DataFrame([r[0] for r in rows]), "synthese")
    trace, events, sweep = [save(pd.DataFrame([item for r in rows for item in r[i]]), name)
                            for i,name in enumerate(["chronologie","episodes","sensibilite"], 1)]
    robust = robustness(summary)
    ml = json.loads(config.ML_METRICS_JSON.read_text(encoding="utf8"))
    predictions = pd.read_csv(config.RESULTS_DIR / "predictions_hors_sujet.csv")
    if not set(predictions.video).issubset(set(summary.video)) or len(predictions) != ml["n_samples"]:
        raise ValueError("Données ML différentes du lot évalué. Relancer l'extraction et l'entraînement.")
    scores = []
    for group, sub in [("Ensemble", predictions), *predictions.groupby("subject")]:
        for model in predictions.columns[4:]:
            report = classification_report(sub.label, sub[model], labels=ml["classes"], output_dict=True, zero_division=0)
            scores.append(dict(sujet=group, modele=model, n=len(sub), accord=(sub.label == sub[model]).mean(),
                               precision_macro=report["macro avg"]["precision"], rappel_macro=report["macro avg"]["recall"],
                               f1_macro=report["macro avg"]["f1-score"], f1_pondere=report["weighted avg"]["f1-score"]))
    save(pd.DataFrame(scores), "validation")
    audit = dict(images=int(summary.images.sum()), secondes=summary.duree_s.sum(), sujets=summary.sujet.nunique(),
                 annotations=independent(trace), apprentissage=ml)
    if ml.get("synthetic_training"):
        audit["comparaison_n2"] = compare(predictions, OUT/"comparaison_n2")
    (OUT/"metriques.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(summary.round(4).to_string(index=False))
    print(robust.round(4).to_string(index=False))
    from src.rapport import render
    render(OUT, summary, trace, events, sweep, robust, audit, predictions)


if __name__ == "__main__":
    main()
