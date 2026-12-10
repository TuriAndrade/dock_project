import os
from pathlib import Path

from dotenv import load_dotenv


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
EXPERIMENTS_DIR = PROJECT_ROOT / os.getenv("EXPERIMENTS_DIR", "experiments")
RESULTS_DIR = PROJECT_ROOT / os.getenv("RESULTS_DIR", "results")
TUNING_DIR = EXPERIMENTS_DIR / "tuning"
PRETRAINING_DIR = EXPERIMENTS_DIR / "pretraining"
ADAPTATION_DIR = EXPERIMENTS_DIR / "adaptation"


# ---------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------

DEFAULT_SEED = 0
DEFAULT_EVAL_SEEDS = [0, 1, 2]
N_ENTITIES = 2000
N_PROFILES = 4
N_DAYS = 240

# Categorical distributions
N_MCC = 60
N_MERCHANTS = 4000
MCC_CONCENTRATION = 0.3
MERCHANT_CONCENTRATION = 0.05

# Entity profiles
PROFILE_MEANS = (3.0, 3.6, 4.2, 3.3)
PROFILE_RATES = (0.35, 0.5, 0.8, 0.45)
PROFILE_BASE_RISKS = (-7.2, -6.5, -5.2, -6.8)

# Event distributions
FRAGILITY_STD = 0.7
LOG_VALUE_STD = 0.7
CHANNEL_BASE_PROB = 0.3
CHANNEL_PROFILE_STEP = 0.1

# Temporal drift
DRIFT_DAY = 120
DRIFT_PROFILE = 1
DRIFT_LOGIT_SHIFT = 0.9

# Fraud generation
VALUE_LOGIT_WEIGHT = 0.8
CHANNEL_LOGIT_WEIGHT = 0.6
FRAUD_LOG_VALUE_SHIFT = 0.5
FRAUD_LOG_VALUE_STD = 0.3

# Confirmation delay
MIN_CONFIRMATION_DELAY = 3
MAX_CONFIRMATION_DELAY = 21


# ---------------------------------------------------------------------
# Experimental protocol
# ---------------------------------------------------------------------

CUTOFFS = (60, 90, 120, 150, 180)
PREDICTION_HORIZON = 30
DECISION_TIME = 180


# ---------------------------------------------------------------------
# Data storage and access
# ---------------------------------------------------------------------

DEFAULT_OUTPUT_MODE = "h5"

EVENTS_DATASET = "events"
EVENT_LABELS_DATASET = "event_labels"
METADATA_DATASET = "metadata"
SUPERVISED_SAMPLES_DATASET = "supervised_samples"
PRETRAINING_SAMPLES_DATASET = "pretraining_samples"
TABULAR_SAMPLES_DATASET = "tabular_samples"
CONFIG_DATASET = "config"
PREPROCESSING_DATASET = "preprocessing"

H5_FILENAME = "dataset.h5"
H5_CHUNK_SIZE = 4096
H5_COMPRESSION = "lzf"
H5_CACHE_SIZE_BYTES = 8 * 1024**2

GENERATION_BATCH_SIZE = 65_536


# ---------------------------------------------------------------------
# Dataset and preprocessing
# ---------------------------------------------------------------------

# Historical windows
TABULAR_WINDOWS = (30, 90)
SEQUENCE_WINDOW_SIZE: int | None = None

# Event representation
CATEGORICAL_FIELDS = ("mcc", "merchant", "channel")
CONTINUOUS_FIELDS = (
    "value",
    # "absolute_time", # No absolute time features for now, enconding absolute time requires planning
    "delta_time",
    "recency",
)

# Numerical preprocessing
VALUE_FLOOR = 1e-8
MIN_STD = 1e-8
TIME_SCALE = N_DAYS  # Think about this better

# Special categorical indices
PAD_ID = 0
UNK_ID = 1
MASK_ID = 2
CATEGORY_OFFSET = max(PAD_ID, UNK_ID, MASK_ID) + 1


# ---------------------------------------------------------------------
# DataLoader defaults
# ---------------------------------------------------------------------

DEFAULT_BATCH_SIZE = 64
DEFAULT_NUM_WORKERS = 0
DEFAULT_PREFETCH_FACTOR = 2
DEFAULT_PERSISTENT_WORKERS = False
DEFAULT_PIN_MEMORY = False
DEFAULT_MULTIPROCESSING_CONTEXT = "spawn"
PRETRAINING_VIEW_SIZE = 30
MIN_PRETRAINING_VIEW_SIZE = 8
DEFAULT_DATA_FRACTION = 1.0
DATA_FRACTIONS = [1.0, 0.5, 0.1, 0.05, 0.01]
