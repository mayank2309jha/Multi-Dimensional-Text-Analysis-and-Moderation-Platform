from pathlib import Path

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

RAW_DATA_PATH = DATA_DIR / "combined_data.csv"

TEXT_COLUMN = "body"
LABEL_COLUMN = "label"
POSITIVE_LABELS = ("deleted", "hidden")  # mapped to 1 (flagged/toxic)
NEGATIVE_LABEL = "nonflagged"            # mapped to 0

SAMPLES_PER_CLASS = 100_000
TEST_SIZE = 0.2
CV_FOLDS = 5

TFIDF_MAX_FEATURES = 5000

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
