"""
Global Configuration for Predictive Maintenance System
"""
import os

# ─── Project Paths ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RAW_SIGNALS_DIR = os.path.join(DATA_DIR, "raw_signals")

# Create directories if they don't exist
for d in [DATA_DIR, MODELS_DIR, RAW_SIGNALS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Signal Parameters ──────────────────────────────────────────
SAMPLING_RATE = 20000          # 20 kHz
SIGNAL_LENGTH = 1024           # samples per snapshot
WINDOW_SIZE = 512              # samples per analysis window
WINDOW_OVERLAP = 256           # overlap between windows

# ─── Synthetic Data Generation ───────────────────────────────────
N_BEARINGS = 4                 # number of bearings to simulate
N_SNAPSHOTS = 700              # time snapshots per bearing (~5 days at 10-min intervals)
BEARING_FREQ_HZ = 120.0        # fundamental bearing frequency
SHAFT_FREQ_HZ = 29.95          # shaft rotational frequency
BPFO_MULTIPLIER = 3.58         # ball pass frequency outer race ratio
BPFI_MULTIPLIER = 5.42         # ball pass frequency inner race ratio
BSF_MULTIPLIER = 2.36          # ball spin frequency ratio

# Degradation parameters
HEALTHY_PHASE_RATIO = 0.60     # first 60% of life is healthy
DEGRADATION_PHASE_RATIO = 0.25 # next 25% is degradation
FAILURE_PHASE_RATIO = 0.15     # last 15% is failure

# ─── Feature Extraction ─────────────────────────────────────────
TIME_DOMAIN_FEATURES = [
    "rms", "peak", "crest_factor", "kurtosis", "skewness",
    "variance", "peak_to_peak", "shape_factor", "impulse_factor"
]

FREQUENCY_DOMAIN_FEATURES = [
    "dominant_freq", "spectral_centroid", "spectral_spread",
    "spectral_energy", "band_energy_ratio"
]

ALL_FEATURES = TIME_DOMAIN_FEATURES + FREQUENCY_DOMAIN_FEATURES

# ─── Fault Detection (Classification) ───────────────────────────
CONDITION_LABELS = {0: "Healthy", 1: "Degrading", 2: "Faulty"}
CONDITION_COLORS = {"Healthy": "#00E676", "Degrading": "#FFD600", "Faulty": "#FF1744"}

# Random Forest
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 15
RF_RANDOM_STATE = 42

# SVM
SVM_KERNEL = "rbf"
SVM_C_RANGE = [0.1, 1, 10, 100]
SVM_GAMMA_RANGE = ["scale", "auto", 0.01, 0.1]

# ─── RUL Prediction (LSTM) ──────────────────────────────────────
LSTM_SEQUENCE_LENGTH = 30      # number of past snapshots to look at
LSTM_UNITS_1 = 64              # first LSTM layer units
LSTM_UNITS_2 = 32              # second LSTM layer units
LSTM_DROPOUT = 0.3
LSTM_DENSE_UNITS = 16
LSTM_LEARNING_RATE = 0.001
LSTM_EPOCHS = 100
LSTM_BATCH_SIZE = 32
LSTM_PATIENCE = 10             # early stopping patience

# ─── Health Thresholds ───────────────────────────────────────────
RUL_HEALTHY_THRESHOLD = 60     # RUL > 60% → Healthy
RUL_WARNING_THRESHOLD = 30     # 30% < RUL ≤ 60% → Warning
                                # RUL ≤ 30% → Critical

# ─── Dashboard ───────────────────────────────────────────────────
DASHBOARD_TITLE = "⚙️ AI Predictive Maintenance System"
DASHBOARD_ICON = "⚙️"
THEME_PRIMARY = "#6C63FF"
THEME_SECONDARY = "#00E676"
THEME_DANGER = "#FF1744"
THEME_WARNING = "#FFD600"
THEME_BG_DARK = "#0E1117"
THEME_CARD_BG = "#1E1E2E"
