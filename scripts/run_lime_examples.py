"""Run LIME on a few real messages using the saved best classical model.

Usage:
    python scripts/run_lime_examples.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from configs import config
from deployment.model_io import load_model_bundle
from src.evaluation.explain import explain

OUTPUT_DIR = config.RESULTS_DIR / "lime_examples"


def pick_examples(n_per_class: int = 2):
    df = pd.read_csv(config.RAW_DATA_PATH)
    df = df.dropna(subset=[config.TEXT_COLUMN])
    df = df[df[config.TEXT_COLUMN].str.split().str.len().between(4, 20)]

    flagged = df[df[config.LABEL_COLUMN] != config.NEGATIVE_LABEL].sample(n_per_class, random_state=0)
    nonflagged = df[df[config.LABEL_COLUMN] == config.NEGATIVE_LABEL].sample(n_per_class, random_state=0)
    return pd.concat([flagged, nonflagged])[config.TEXT_COLUMN].tolist()


def main():
    model, vectorizer, model_name = load_model_bundle()
    print(f"Explaining predictions from: {model_name}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for i, text in enumerate(pick_examples()):
        print(f"\n{'=' * 60}\nMessage: {text!r}")
        exp = explain(text, model, vectorizer)
        print("Top contributing tokens (toward 'flagged'):")
        for token, weight in exp.as_list():
            print(f"  {token:>20s}  {weight:+.4f}")
        out_path = OUTPUT_DIR / f"example_{i}.html"
        exp.save_to_file(out_path)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
