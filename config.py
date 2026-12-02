"""
Configuration module for Flight Delay Prediction System.
All paths are dynamically resolved relative to this file's root directory.
"""
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATASET_LEGACY_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

# Dataset Files discovery (checks data/raw first, falls back to dataset/)
def get_dataset_file(filename: str) -> Path:
    raw_path = DATA_RAW_DIR / filename
    if raw_path.exists():
        return raw_path
    legacy_path = DATASET_LEGACY_DIR / filename
    if legacy_path.exists():
        return legacy_path
    return raw_path

AIRLINES_FILE = get_dataset_file("airlines.csv")
AIRPORTS_FILE = get_dataset_file("airports.csv")
FLIGHTS_FILE = get_dataset_file("flights.csv")

# Processed Data & Artifacts
PROCESSED_DATA_FILE = DATA_PROCESSED_DIR / "processed_flights.parquet"
DELAY_REASONS_CACHE_FILE = DATA_PROCESSED_DIR / "delay_reasons_cache.parquet"
PREPROCESSOR_FILE = MODELS_DIR / "preprocessor.joblib"
METRICS_FILE = MODELS_DIR / "model_metrics.json"
METADATA_FILE = MODELS_DIR / "metadata.json"

# Feature Definitions (Strict Pre-Departure Features - Zero Data Leakage)
NUMERICAL_FEATURES = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "SCHEDULED_DEPARTURE_HOUR",
    "SCHEDULED_TIME",
    "DISTANCE",
]

CATEGORICAL_FEATURES = [
    "AIRLINE",
    "ORIGIN_AIRPORT_TOP",
    "DESTINATION_AIRPORT_TOP",
]

ALL_MODEL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "DELAY_STATUS"
DELAY_THRESHOLD_MINUTES = 15  # FAA definition: arrival delay > 15 mins

# Training Hyperparameters
RANDOM_STATE = 42
TEST_SIZE = 0.20
CHUNK_SIZE = 200_000
SAMPLE_SIZE_LIMIT = 120_000
TOP_AIRPORTS_COUNT = 30

# Supported Classification Algorithms
MODELS_CONFIG = {
    "Decision Tree": {
        "file": "decision_tree.joblib",
        "description": "Non-linear decision tree classifier with balanced class weighting and max depth constraint to prevent overfitting.",
    },
    "Random Forest": {
        "file": "random_forest.joblib",
        "description": "Bagging ensemble of randomized decision trees providing superior variance reduction and high ROC-AUC.",
    },
    "Logistic Regression": {
        "file": "logistic_regression.joblib",
        "description": "Linear probabilistic classifier using L2 ridge penalty and balanced class weighting.",
    },
    "Gaussian Naive Bayes": {
        "file": "gaussian_nb.joblib",
        "description": "Fast probabilistic classifier assuming feature conditional independence under Gaussian distributions.",
    },
}

# Dark Aviation Theme Colors (Exact user specifications)
THEME_COLORS = {
    "main_bg": "#050807",
    "secondary_bg": "#0A110D",
    "card_bg": "#0D1711",
    "neon_green": "#39FF14",
    "bright_green": "#00FF88",
    "forest_green": "#123524",
    "border_green": "#1D6638",
    "text": "#F4FFF5",
    "text_muted": "#8EA695",
    "danger": "#FF4444",
    "warning": "#FFAA00",
}

# Delay Reason Columns
DELAY_REASON_COLUMNS = [
    "AIRLINE_DELAY",
    "WEATHER_DELAY",
    "AIR_SYSTEM_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "SECURITY_DELAY",
]

DELAY_REASON_LABELS = {
    "AIRLINE_DELAY": "Airline (Carrier) Delay",
    "WEATHER_DELAY": "Weather Delay",
    "AIR_SYSTEM_DELAY": "Air System / NAS Delay",
    "LATE_AIRCRAFT_DELAY": "Late Aircraft Delay",
    "SECURITY_DELAY": "Security Delay",
}

DELAY_REASON_DESCRIPTIONS = {
    "AIRLINE_DELAY": "Carrier turnaround, maintenance, crew scheduling, aircraft servicing, and passenger baggage operations.",
    "WEATHER_DELAY": "Severe meteorological conditions including thunderstorms, blizzards, wind shear, and low visibility.",
    "AIR_SYSTEM_DELAY": "National Aviation System (NAS) routing, FAA air traffic flow management, runway congestion, and volume surges.",
    "LATE_AIRCRAFT_DELAY": "Previous flight arrival delay cascading downstream across connecting flight legs of the same airframe.",
    "SECURITY_DELAY": "TSA terminal breaches, baggage re-screening, unauthorized concourse access, and security clearance delays.",
}

# Flask Server Settings
FLASK_HOST = "127.0.0.1"
FLASK_PORT = 5000
DEBUG = True
