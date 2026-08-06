"""Stage 6: combine classical + DistilBERT (+ RNN, once available) into one table.

Usage:
    python scripts/build_comparison_table.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from configs import config

COLUMNS = ["model", "family", "accuracy", "precision", "recall", "f1", "params", "notes"]


def load_classical_rows():
    df = pd.read_csv(config.RESULTS_DIR / "baseline_results.csv")
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "model": r["model"],
                "family": "classical",
                "accuracy": r["accuracy"],
                "precision": r["precision"],
                "recall": r["recall"],
                "f1": r["f1"],
                "params": "~5k TF-IDF features" if r["model"] != "majority_baseline" else "—",
                "notes": f"train {r['train_time_s']:.3f}s / predict {r['predict_time_s']:.4f}s"
                if pd.notna(r["train_time_s"])
                else "baseline, no training",
            }
        )
    return rows


def load_distilbert_row():
    path = config.RESULTS_DIR / "distilbert_eval_metrics.json"
    if not path.exists():
        return {
            "model": "distilbert",
            "family": "transformer",
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "params": "66M",
            "notes": "pending — Kaggle run not yet complete",
        }
    metrics = json.loads(path.read_text())
    return {
        "model": "distilbert",
        "family": "transformer",
        "accuracy": metrics["eval_accuracy"],
        "precision": metrics["eval_precision"],
        "recall": metrics["eval_recall"],
        "f1": metrics["eval_f1"],
        "params": "66M",
        "notes": "3 epochs, 200k rows, Kaggle T4x2, fp16",
    }


def load_rnn_row():
    path = config.RESULTS_DIR / "rnn_eval_metrics.json"
    if not path.exists():
        return {
            "model": "simple_rnn",
            "family": "deep_learning",
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "params": "n/a",
            "notes": "pending — kaggle/toxic_chat_rnn_finetune.ipynb not yet run",
        }
    metrics = json.loads(path.read_text())
    return {
        "model": "simple_rnn",
        "family": "deep_learning",
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "params": "n/a",
        "notes": "7 epochs, 200k rows, fixed pipeline",
    }


def main():
    rows = load_classical_rows() + [load_rnn_row(), load_distilbert_row()]
    table = pd.DataFrame(rows, columns=COLUMNS).sort_values("f1", ascending=False, na_position="last")
    out_path = config.RESULTS_DIR / "comparison_table.csv"
    table.to_csv(out_path, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
