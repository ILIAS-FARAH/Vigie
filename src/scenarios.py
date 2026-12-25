"""Scénarios d'entraînement déterministes, sans lecture des vidéos de test."""
import numpy as np
import pandas as pd

import config
from src.calibrator import CalibrationResult
from src.decision_engine import DecisionEngine
from src.detector import FaceMetrics
from src.feature_engineer import FeatureEngineer


def simulate(seed, case):
    """Mesures synthétiques de 14 s, avec bruit et plusieurs types de signes."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    ear, pitch = u(.22,.36), u(-10,10)
    threshold = float(np.clip(ear * config.EAR_CLOSED_RATIO,
                              config.EAR_THRESHOLD_MIN, config.EAR_THRESHOLD_MAX))
    ref = CalibrationResult(ear, threshold, pitch, 0., 90, 90, 0, 3000)
    fps = int(rng.choice([15,20,25,30]))
    start = u(3.1,4.1)
    # Durées et amplitudes varient de part et d'autre des seuils.
    eye, mouth, nod, drop = [
        (u(.1,.4),0,0,0), (u(.42,.96),0,0,0),
        (u(1.05,1.95),0,0,0), (u(2.05,3.7),0,0,0),
        (0,u(2.1,4.5),0,0), (0,0,u(1,4),u(13,17)),
        (0,0,u(1,4),u(19,35)), (0,0,u(.2,.78),u(20,35)),
        (u(.6,2.3),u(2.2,4.5),0,0), (0,u(2.3,4),u(1,3),u(15,32)),
        (u(.5,1.8),0,u(1.2,3.4),u(19,32)), (0,0,u(1.2,3.5),u(19,32)),
    ][case]
    t_eye = start + (u(0,3) if mouth or nod else 0)
    t_nod = start + (u(0,2) if mouth else 0)
    base_mar, baseline, closed = u(.05,.33),u(.93,1.13),u(.1,.65)
    blink = u(6,10)
    values = []
    for i in range(14*fps):
        t = i/fps
        shut = 0 <= t-t_eye < eye or 0 <= t-blink < .18
        opening = closed if shut else baseline
        jaw = .86 if 0 <= t-start < mouth else base_mar
        bending = 0 <= t-t_nod < nod or (case == 11 and 0 <= t-t_nod-5 < nod)
        angle = drop if bending else 0
        values.append(FaceMetrics(
            detected=True, ear=ear*(opening+rng.normal(0,.045)),
            mar=jaw+rng.normal(0,.035), pitch=pitch-angle+rng.normal(0,1.3),
            head_pose_valid=True, timestamp_ms=int(t*1000)))
    return ref, values


def training_scenarios(repetitions=10):
    """Les mêmes simulations sont ajoutées à chaque pli, uniquement côté apprentissage."""
    rows = []
    for case in range(12):
        for repeat in range(repetitions):
            ref, sequence = simulate(config.ML_RANDOM_STATE+case*1000+repeat, case)
            engine = DecisionEngine(ref)
            features = FeatureEngineer(ref.ear_reference, ref.pitch_reference, ref.ear_threshold)
            for i, m in enumerate(sequence):
                target = engine.update(m, m.timestamp_ms).level
                row = features.update(m, m.timestamp_ms)
                if row is not None and i % 2 == 0:
                    rows.append({"label":target, **row})
    df = pd.DataFrame(rows)
    return df[list(config.FEATURE_NAMES)], df.label.to_numpy()
