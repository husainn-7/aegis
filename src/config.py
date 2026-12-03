from pathlib import Path

# ================= PROJECT PATHS =================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
VISUALIZATION_DIR = ROOT_DIR / "visualizations"

# ================= DATASETS =================

EARLY_DATASET = DATA_DIR / "ml_early_prediction.csv"

POST_INCIDENT_DATASET = (
    DATA_DIR / "ml_post_incident.csv"
)

COMPARISON_DATASET = (
    DATA_DIR / "ml_comparison_cohort.csv"
)

# ================= REPRODUCIBILITY =================

RANDOM_STATE = 42

# ================= MODEL CONFIGURATION =================

TARGET = "Loss"

IDENTIFIER_COLUMNS = [
    "Incident_ID",
    "Source",
    "Date",
]

CATEGORICAL_FEATURES = [
    "Country",
    "Server_Family",
    "Encoding",
    "DayOfWeek",
]

TEMPORAL_FEATURES = [
    "Year",
    "Month",
    "Quarter",
    "Day",
    "Weekend",
]

EARLY_FEATURES = (
    CATEGORICAL_FEATURES
    + TEMPORAL_FEATURES
)

POST_INCIDENT_FEATURES = (
    EARLY_FEATURES
    + ["Ransom", "DownTime"]
)

# ================= TEMPORAL SPLIT =================

TRAIN_END_YEAR = 2023
VALIDATION_YEAR = 2024
TEST_YEAR = 2025

# ================= EXPECTED RECORD COUNTS =================

EXPECTED_RECORDS = {
    "early": 368609,
    "post_incident": 361837,
    "comparison": 361837,
}