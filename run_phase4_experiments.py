"""Phase 4: multi-seed baseline vs. structure-aware comparison.

Trains DistilBERT on raw text (baseline) and structure-distilled text
(Phase 3's masking) across 3 seeds each, so the comparison isn't a single
lucky/unlucky run -- the LOGIC test set is only 300 examples, small enough
that seed variance and sampling noise both matter.

    python run_phase4_experiments.py
"""
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SEEDS = [42, 1, 2]
COMMON_ARGS = ["--epochs", "5", "--batch-size", "8", "--max-length", "96", "--cpu"]


def run_cmd(args, label):
    print(f"\n{'=' * 70}\nRunning: {label}\n{'=' * 70}")
    result = subprocess.run([sys.executable] + args, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"FAILED: {label} (exit code {result.returncode})")
    return result.returncode


def main():
    Path("results/runs").mkdir(parents=True, exist_ok=True)

    # Baseline (raw text). seed=42 already trained as models/fallacy_distilbert
    # -- reuse it instead of retraining. Only seeds 1, 2 are new.
    for seed in SEEDS:
        if seed == 42:
            print("\nSkipping baseline seed=42 (reusing existing models/fallacy_distilbert)")
            continue
        run_cmd(
            [
                "train_fallacy.py",
                "--seed", str(seed),
                "--metrics-out", f"results/runs/baseline_seed{seed}.json",
                "--save-model-dir", f"models/fallacy_baseline_seed{seed}",
            ]
            + COMMON_ARGS,
            f"baseline (raw text), seed={seed}",
        )

    # Structure-aware (Phase 3 masked text), all 3 seeds are new runs.
    # --add-mask-tokens registers [MSKn] as real vocabulary instead of letting
    # it shatter into meaningless WordPiece fragments (see train.py).
    for seed in SEEDS:
        run_cmd(
            [
                "train_fallacy.py",
                "--seed", str(seed),
                "--train-csv", "data/fallacy/train_structaware.csv",
                "--dev-csv", "data/fallacy/dev_structaware.csv",
                "--test-csv", "data/fallacy/test_structaware.csv",
                "--metrics-out", f"results/runs/structaware_seed{seed}.json",
                "--save-model-dir", f"models/fallacy_structaware_seed{seed}",
                "--add-mask-tokens",
            ]
            + COMMON_ARGS,
            f"structure-aware (masked text), seed={seed}",
        )

    print("\nAll Phase 4 training runs complete.")


if __name__ == "__main__":
    main()
