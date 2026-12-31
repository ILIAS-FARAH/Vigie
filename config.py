# -*- coding: utf-8 -*-
"""
Configuration centrale du projet PFA.

Tous les chemins, seuils, durees, indices de landmarks et couleurs sont
centralises ici afin de pouvoir ajuster le systeme sans modifier le code
metier (detector / calibrator / decision_engine / alert_manager).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Chemins du projet
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VIDEOS_DIR = BASE_DIR / "videos_brutes"          # dossier d'origine (conservé)
DATA_DIR = BASE_DIR / "data"
DATA_VIDEOS_DIR = DATA_DIR / "videos_brutes"     # arbrescence demandée (liens vers les 4 .avi)
LABELED_DIR = DATA_DIR / "videos_labellees"      # sous-dossiers awake/ drowsy/ ... (optionnel)
ANNOTATIONS_CSV = DATA_DIR / "annotations.csv"   # intervalles start_s/end_s/label (optionnel)
DATASET_CSV = DATA_DIR / "dataset_features.csv"
RESULTS_DIR = BASE_DIR / "resultats_task2"
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"

FACE_LANDMARKER_MODEL = MODELS_DIR / "face_landmarker.task"
DROWSINESS_MODEL_PATH = MODELS_DIR / "drowsiness_model.pkl"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

EVENTS_CSV = LOGS_DIR / "evenements_somnolence.csv"
COMPARISON_CSV = RESULTS_DIR / "tableau_comparatif.csv"
COMPARISON_SYNTHESIS_CSV = RESULTS_DIR / "tableau_comparatif_synthese.csv"
COMPARISON_ML_CSV = RESULTS_DIR / "comparaison_baseline_ml.csv"
COMPARISON_ML_TXT = RESULTS_DIR / "comparaison_baseline_ml.txt"
COMPARISON_ML_PNG = RESULTS_DIR / "comparaison_baseline_ml.png"
COMPARISON_LEVELS_PNG = RESULTS_DIR / "comparaison_niveaux_baseline_ml.png"
FEATURE_IMPORTANCE_CSV = RESULTS_DIR / "importance_features.csv"
ML_METRICS_JSON = RESULTS_DIR / "ml_metrics.json"
ML_CONFUSION_CSV = RESULTS_DIR / "ml_matrice_confusion.csv"

VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv", ".m4v")

# ---------------------------------------------------------------------------
# Acquisition video (R1)
# ---------------------------------------------------------------------------
WEBCAM_INDEX = 0
DEFAULT_FPS = 30.0
WINDOW_NAME = "PFA - Detection de somnolence du conducteur"
MIRROR_WEBCAM = True
MAX_FRAMES_DEFAULT = 0  # 0 = aucune limite

# ---------------------------------------------------------------------------
# MediaPipe Face Landmarker
# ---------------------------------------------------------------------------
NUM_FACES = 1
MIN_EYE_CONTRAST = 1.0  # zone quasiment uniforme, niveaux de gris 0 à 255
MIN_FACE_DETECTION_CONFIDENCE = 0.5
MIN_FACE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
USE_CPU_ONLY = True

# Maillage complet : desactive par defaut (cout CPU). Les yeux, la bouche,
# le contour du visage et l'axe de la tete restent toujours affiches.
SHOW_FULL_MESH = False
MESH_CONNECTION_STEP = 3  # sous-echantillonnage du maillage complet

# ---------------------------------------------------------------------------
# Indices de landmarks MediaPipe Face Mesh (478 points)
# ---------------------------------------------------------------------------
# Oeil droit : p1 a p6 (Soukupova & Cech, 2016)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
# Oeil gauche : p1 a p6
LEFT_EYE = (362, 385, 387, 263, 373, 380)

# MAR : ouverture verticale interne des levres / largeur des commissures.
# p1=commissure gauche, p2..p4 = levre superieure interne,
# p5=commissure droite, p6..p8 = levre inferieure interne.
MOUTH_MAR = (78, 82, 13, 312, 308, 317, 14, 87)
MOUTH_CONTOUR = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    409, 270, 269, 267, 0, 37, 39, 40, 185,
)
MOUTH_INNER_CONTOUR = (
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    191, 80, 81, 82, 13, 312, 311, 310, 415,
)

# Points 2D utilises pour cv2.solvePnP
HEAD_POSE_LANDMARKS = (
    1,    # bout du nez
    152,  # menton
    33,   # coin externe oeil gauche
    263,  # coin externe oeil droit
    61,   # coin gauche de la bouche
    291,  # coin droit de la bouche
)

# Modele 3D generique du visage (millimetres).
# Repere retenu : X a droite, Y vers le bas, Z vers l'avant.
# -> un hochement de tete (regard vers le bas) fait DIMINUER le pitch.
HEAD_POSE_MODEL_3D = (
    (0.0, 0.0, 0.0),          # nez
    (0.0, 63.6, 12.5),        # menton
    (-43.3, -32.7, 26.0),     # oeil gauche
    (43.3, -32.7, 26.0),      # oeil droit
    (-28.9, 28.9, 24.1),      # bouche gauche
    (28.9, 28.9, 24.1),       # bouche droite
)

PITCH_SMOOTHING_ALPHA = 0.35  # filtre EMA (0 = tres lisse, 1 = brut)
OBSERVATION_WINDOW_MS = 30000
MAX_SAMPLE_GAP_MS = 250
FACE_LOST_RESET_MS = 700      # au-dela, on reinitialise les filtres
MAX_ABS_PITCH_DEG = 80.0      # securite contre les poses aberrantes
MAX_ABS_YAW_DEG = 75.0

# ---------------------------------------------------------------------------
# Calibration automatique (R9)
# ---------------------------------------------------------------------------
CALIBRATION_DURATION_MS = 3000
CALIBRATION_MAX_DURATION_MS = 9000  # prolongation si le visage est absent
CALIBRATION_MIN_SAMPLES = 20
CALIBRATION_EAR_FALLBACK = 0.30
CALIBRATION_PITCH_FALLBACK = 0.0
CALIBRATION_YAW_FALLBACK = 0.0
CALIBRATION_MIN_VALID_EAR = 0.10
CALIBRATION_MAX_VALID_EAR = 0.60
EAR_CLOSED_RATIO = 0.78  # seuil dynamique = 78 % de l'EAR moyen
EAR_THRESHOLD_MIN = 0.10
EAR_THRESHOLD_MAX = 0.35

# Webcam baseline uniquement : tolerer les paupieres detendues et les clignements.
WEBCAM_EAR_CLOSED_RATIO = 0.60
WEBCAM_EYE_ALERT_MS = 800
WEBCAM_RECOVERY_MS = 200

# ---------------------------------------------------------------------------
# Clignements / fermetures (R4)
# ---------------------------------------------------------------------------
BLINK_MIN_MS = 100          # duree minimale d'un clignement normal
BLINK_MAX_MS = 400          # au-dela : clignement lent
SLOW_BLINK_MIN_MS = BLINK_MAX_MS + 1     # 400 ms - 1 s : fatigue precoce (niveau 1)
PROLONGED_CLOSURE_MS = 1000  # fermeture prolongee (niveau 2)
CRITICAL_CLOSURE_MS = 2000   # micro-sommeil / danger (niveau 3)
CLOSURE_NOISE_MIN_FRAMES = 2

# ---------------------------------------------------------------------------
# Baillements (R7)
# ---------------------------------------------------------------------------
MAR_YAWN_THRESHOLD = 0.60
YAWN_MIN_MS = 2000
YAWN_RELEASE_MS = 350   # hysteresis pour ne pas couper un baillement
YAWN_MIN_FRAMES = 5

# ---------------------------------------------------------------------------
# Hochements de tete (R8)
# ---------------------------------------------------------------------------
NOD_MODERATE_DROP_DEG = 12.0
NOD_MODERATE_MIN_MS = 800
NOD_STRONG_DROP_DEG = 18.0
NOD_STRONG_MIN_MS = 800
NOD_RELEASE_MS = 300
NOD_MAX_YAW_DEVIATION_DEG = 32.0  # evite les faux positifs tete tournee

# ---------------------------------------------------------------------------
# Machine a etats / alertes progressives (R5, R6, R10)
# ---------------------------------------------------------------------------
SIGN_MEMORY_MS = 3000          # fenetre de cumul de deux signes
LEVEL_HOLD_MS = {1: 1500, 2: 2200, 3: 2500}
LEVEL3_RECOVERY_MS = 1500       # retour a l'eveil avant de baisser le niveau 3
ALERT_L1_REMINDER_S = 8.0       # rappel sonore doux si niveau 1 persistant
ALERT_L2_REPEAT_S = 2.6         # repetition de la double tonalite
ALERT_L3_REPEAT_S = 0.55        # repetition de l'alarme d'urgence

# ---------------------------------------------------------------------------
# Couleurs BGR (OpenCV)
# ---------------------------------------------------------------------------
COLOR_BG = (18, 18, 18)
COLOR_TEXT = (240, 240, 240)
COLOR_MUTED = (165, 165, 165)
COLOR_OK = (90, 205, 90)
COLOR_L1 = (0, 215, 255)     # jaune
COLOR_L2 = (0, 145, 255)     # orange
COLOR_L3 = (0, 0, 255)       # rouge
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_EYE = (80, 220, 255)
COLOR_MOUTH = (255, 120, 220)
COLOR_AXIS_X = (60, 60, 255)
COLOR_AXIS_Y = (60, 255, 60)
COLOR_AXIS_Z = (255, 160, 60)

LEVEL_COLORS = {0: COLOR_OK, 1: COLOR_L1, 2: COLOR_L2, 3: COLOR_L3}
LEVEL_LABELS = {
    0: "EVEILLE",
    1: "NIVEAU 1 - FATIGUE PRECOCE",
    2: "NIVEAU 2 - SOMNOLENCE AVEREE",
    3: "NIVEAU 3 - DANGER CRITIQUE",
}
LEVEL_LABELS_CSV = {
    0: "AUCUN",
    1: "NIVEAU 1",
    2: "NIVEAU 2",
    3: "NIVEAU 3",
}

# ---------------------------------------------------------------------------
# Task 2 : rapports et graphiques
# ---------------------------------------------------------------------------
PLOT_DPI = 200
PLOT_FIGSIZE = (15.0, 12.0)
PLOT_STYLE = "seaborn-v0_8-whitegrid"
REPORT_COLUMNS = (
    "Sujet",
    "Lunettes",
    "Duree_video_s",
    "FPS_traitement",
    "EAR_moyen_ouvert",
    "Seuil_EAR",
    "EAR_min",
    "Clignements_normaux",
    "Duree_moy_clignement_ms",
    "Duree_moy_clignement_frames",
    "Fermetures_prolongees",
    "Baillements",
    "Hochements",
    "Alertes_N1",
    "Alertes_N2",
    "Alertes_N3",
    "Niveau_max",
)

# ---------------------------------------------------------------------------
# Ingenierie des caracteristiques temporelles (architecture hybride)
# ---------------------------------------------------------------------------
WINDOW_SIZE = 45                 # nombre d'images par fenetre glissante
WINDOW_STRIDE = 1                # pas d'extraction hors-ligne (1 = chaque frame)
WINDOW_MIN_VALID_RATIO = 0.60    # ignore les fenetres avec trop de visages absents
FEATURE_EPS = 1e-6               # evite la division par zero lors de la normalisation

FEATURE_NAMES = (
    "ear_norm_mean",
    "ear_norm_std",
    "ear_norm_min",
    "ear_norm_max",
    "mar_mean",
    "mar_std",
    "mar_min",
    "mar_max",
    "pitch_rel_mean",
    "pitch_rel_std",
    "pitch_rel_min",
    "pitch_rel_max",
    "perclos",
    "delta_ear",
    "delta_mar",
    "delta_pitch",
    "ear_norm_slope",
    "mar_slope",
    "mouth_open_ratio",
    "face_valid_ratio",
    "closed_run_s", "mouth_run_s", "nod_run_s",
    "closed_peak_6s", "mouth_peak_6s", "nod_peak_6s", "pitch_drop_peak_6s",
)
ML_LABEL_NAMES = {0: "EVEILLE", 1: "FATIGUE", 2: "SOMNOLENCE", 3: "DANGER"}

# Labellisation assistee : dossiers reconnus dans data/videos_labellees/
LABEL_DIR_MAP = {
    "awake": 0, "eveille": 0, "n0": 0, "level0": 0,
    "light": 1, "fatigue": 1, "drowsy_light": 1, "n1": 1, "level1": 1,
    "drowsy": 2, "somnolent": 2, "n2": 2, "level2": 2,
    "critical": 3, "danger": 3, "microsleep": 3, "n3": 3, "level3": 3,
}

# ---------------------------------------------------------------------------
# Modele ML leger, entrainement et decisions (CPU uniquement)
# ---------------------------------------------------------------------------
ML_RANDOM_STATE = 42
ML_CV_SPLITS = 5
ML_N_ESTIMATORS = 180
ML_MAX_DEPTH = 12
ML_MIN_SAMPLES_LEAF = 3
ML_EMA_ALPHA = 0.25              # lissage des probabilites (0 = tres lisse)
ML_VOTE_WINDOW = 9               # vote majoritaire sur les dernieres predictions
ML_MIN_CONFIDENCE = 0.45         # confidence minimale pour quitter le niveau 0
ML_HOLD_MS = 1200                # maintien du niveau avant descente (anti-scintillement)
# La forêt RF-4 résume déjà six secondes. Limiter le second maintien en sortie.
ML_PEAK_FILTER = dict(alpha=0.5, votes=3, hold_ms=150, critical_hold_ms=150)
ML_PROB_LEVEL_MAP = {            # classes du modele -> niveaux d'alerte R10
    0: 0,
    1: 1,
    2: 2,
    3: 3,
}


def ensure_directories() -> None:
    """Cree les dossiers de donnees et de sortie si necessaire."""
    for folder in (
        VIDEOS_DIR, DATA_DIR, DATA_VIDEOS_DIR, LABELED_DIR,
        RESULTS_DIR, LOGS_DIR, MODELS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def list_videos(folder: Optional[Path] = None) -> list[Path]:
    """
    Retourne les videos disponibles, triees.

    Par defaut, data/videos_brutes/ est prioritaire (arborescence hybride),
    avec repli sur le dossier d'origine videos_brutes/ si besoin.
    """
    candidates = [Path(folder)] if folder is not None else [DATA_VIDEOS_DIR, VIDEOS_DIR]
    for directory in candidates:
        if not directory.exists():
            continue
        videos = sorted(
            p for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        if videos:
            return videos
    return []
