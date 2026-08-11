"""Phase 1: rigorous evaluation of the fallacy classifier baseline.

    python evaluate_fallacy.py

Produces confusion matrix, per-class report, and calibration (ECE +
reliability diagram) for both in-domain (LOGIC test) and out-of-domain
(LogicClimate) splits.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from configs import config
from src.fallacy.data import load_climate_test, load_test
from src.fallacy.evaluate import evaluate_split, load_model

MODEL_DIR = config.PROJECT_ROOT / "models" / "fallacy_distilbert"
OUTPUT_DIR = config.PROJECT_ROOT / "results" / "fallacy_eval"


def run():
    print(f"Loading model from {MODEL_DIR}")
    model, tokenizer = load_model(MODEL_DIR)

    test_df = load_test()
    climate_df = load_climate_test()
    print(f"In-domain test: {len(test_df)}  OOD (LogicClimate): {len(climate_df)}")

    evaluate_split(model, tokenizer, test_df, OUTPUT_DIR, prefix="indomain_test")
    evaluate_split(model, tokenizer, climate_df, OUTPUT_DIR, prefix="ood_logicclimate")

    print(f"\nAll artifacts saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    run()
