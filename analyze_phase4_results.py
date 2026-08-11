"""Phase 4 analysis: aggregate multi-seed results + paired bootstrap CI on
the baseline-vs-structure-aware delta (seed=42 pair), since the 300-example
test set is small enough that a single point estimate isn't trustworthy on
its own (see README/DEVELOPER_GUIDE discussion of dataset size).

    python analyze_phase4_results.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from configs import config
from src.fallacy.evaluate import load_model, predict

RUNS_DIR = config.PROJECT_ROOT / "results" / "runs"
N_BOOTSTRAP = 1000
RNG_SEED = 42


def ensure_seed42_baseline_metrics():
    """The existing models/fallacy_distilbert is the seed=42 baseline but has
    no results/runs/*.json (it predates this experiment structure) -- generate
    one so aggregation code can treat all 3 seeds uniformly."""
    out_path = RUNS_DIR / "baseline_seed42.json"
    if out_path.exists():
        return
    from src.fallacy.data import load_test

    model, tokenizer = load_model(config.PROJECT_ROOT / "models" / "fallacy_distilbert")
    test_df = load_test()
    preds, _ = predict(model, tokenizer, test_df["text"].tolist())
    f1 = f1_score(test_df["label"].values, preds, average="macro", zero_division=0)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"model_name": "distilbert-base-uncased", "seed": 42, "test_metrics": {"test_f1_macro": float(f1)}}, f, indent=2)
    print(f"Generated {out_path} from existing models/fallacy_distilbert")


def load_seed_metrics(prefix):
    f1s = []
    for f in sorted(RUNS_DIR.glob(f"{prefix}_seed*.json")):
        with open(f) as fh:
            d = json.load(fh)
        f1s.append(d["test_metrics"]["test_f1_macro"])
    return f1s


def paired_bootstrap(baseline_preds, structaware_preds, y_true, n_bootstrap=N_BOOTSTRAP, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        f1_base = f1_score(y_true[idx], baseline_preds[idx], average="macro", zero_division=0)
        f1_struct = f1_score(y_true[idx], structaware_preds[idx], average="macro", zero_division=0)
        deltas.append(f1_struct - f1_base)
    deltas = np.array(deltas)
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    p_positive = float((deltas > 0).mean())
    return {
        "mean_delta": float(deltas.mean()),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "p_structaware_better": p_positive,
    }


def main():
    ensure_seed42_baseline_metrics()

    baseline_f1s = load_seed_metrics("baseline")
    structaware_f1s = load_seed_metrics("structaware")

    print("\n=== Multi-seed aggregate (test F1-macro) ===")
    print(f"Baseline (raw text):        {np.mean(baseline_f1s):.4f} +/- {np.std(baseline_f1s):.4f}  (seeds: {baseline_f1s})")
    print(f"Structure-aware (masked):   {np.mean(structaware_f1s):.4f} +/- {np.std(structaware_f1s):.4f}  (seeds: {structaware_f1s})")
    print(f"Mean delta: {np.mean(structaware_f1s) - np.mean(baseline_f1s):+.4f}")

    # Paired bootstrap on the seed=42 pair, evaluated on the same 300 test items.
    from src.fallacy.data import load_test

    test_df = load_test()
    y_true = test_df["label"].values

    baseline_model, baseline_tok = load_model(config.PROJECT_ROOT / "models" / "fallacy_distilbert")
    baseline_preds, _ = predict(baseline_model, baseline_tok, test_df["text"].tolist())

    structaware_test_df = pd.read_csv(config.DATA_DIR / "fallacy" / "test_structaware.csv")
    structaware_model, structaware_tok = load_model(config.PROJECT_ROOT / "models" / "fallacy_structaware_seed42")
    structaware_preds, _ = predict(structaware_model, structaware_tok, structaware_test_df["text"].tolist())

    boot = paired_bootstrap(baseline_preds, structaware_preds, y_true)
    print("\n=== Paired bootstrap (seed=42, 1000 resamples of the 300-example test set) ===")
    print(f"Mean delta (structure-aware - baseline): {boot['mean_delta']:+.4f}")
    print(f"95% CI: [{boot['ci_95_low']:+.4f}, {boot['ci_95_high']:+.4f}]")
    print(f"P(structure-aware > baseline): {boot['p_structaware_better']:.3f}")

    result = {
        "multi_seed": {
            "baseline_f1_macro": baseline_f1s,
            "structaware_f1_macro": structaware_f1s,
            "baseline_mean": float(np.mean(baseline_f1s)),
            "baseline_std": float(np.std(baseline_f1s)),
            "structaware_mean": float(np.mean(structaware_f1s)),
            "structaware_std": float(np.std(structaware_f1s)),
        },
        "paired_bootstrap_seed42": boot,
    }
    out_path = RUNS_DIR / "phase4_analysis.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
