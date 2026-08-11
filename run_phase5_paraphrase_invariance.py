"""Phase 5: paraphrase-invariance robustness test.

Generates structure-preserving paraphrases (content words swapped via
WordNet/entity pools, connectives/quantifiers untouched) of the test set,
then measures how often each model's prediction flips between the original
and the paraphrase.

Note on interpreting the two flip rates: the structure-aware model's input
*is* the structure-distilled text, which by construction abstracts away
content words -- so its flip rate is expected to be near-zero largely by
definition, not a deep empirical finding on its own. The genuinely
informative number is the baseline's flip rate on raw text: a high flip
rate under a paraphrase that preserves the same logical form is direct
evidence the baseline relies on surface lexical cues rather than argument
structure.

    python run_phase5_paraphrase_invariance.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from configs import config
from src.fallacy.data import ID2LABEL, load_test
from src.fallacy.evaluate import load_model, predict
from src.fallacy.paraphrase import generate_paraphrases
from src.fallacy.structure import distill_dataframe, get_nlp

OUTPUT_DIR = config.PROJECT_ROOT / "results" / "fallacy_paraphrase_invariance"


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    nlp = get_nlp()

    test_df = load_test()
    print(f"Generating structure-preserving paraphrases for {len(test_df)} test examples...")
    paraphrases = generate_paraphrases(test_df["text"].tolist(), seed=42)
    para_df = test_df.copy()
    para_df["text"] = paraphrases

    # --- Baseline: raw text vs. paraphrased raw text ---
    baseline_model, baseline_tok = load_model(config.PROJECT_ROOT / "models" / "fallacy_distilbert")
    baseline_preds_orig, _ = predict(baseline_model, baseline_tok, test_df["text"].tolist())
    baseline_preds_para, _ = predict(baseline_model, baseline_tok, para_df["text"].tolist())
    baseline_flips = (baseline_preds_orig != baseline_preds_para)
    baseline_flip_rate = float(baseline_flips.mean())

    # --- Structure-aware: masked text vs. masked(paraphrased text) ---
    structaware_test_df = pd.read_csv(config.DATA_DIR / "fallacy" / "test_structaware.csv")
    para_structaware_df = distill_dataframe(para_df, nlp=nlp)

    structaware_model, structaware_tok = load_model(config.PROJECT_ROOT / "models" / "fallacy_structaware_seed42")
    structaware_preds_orig, _ = predict(structaware_model, structaware_tok, structaware_test_df["text"].tolist())
    structaware_preds_para, _ = predict(structaware_model, structaware_tok, para_structaware_df["text"].tolist())
    structaware_flips = (structaware_preds_orig != structaware_preds_para)
    structaware_flip_rate = float(structaware_flips.mean())

    print(f"\nBaseline (raw text) flip rate:         {baseline_flip_rate:.4f}  ({baseline_flips.sum()}/{len(test_df)})")
    print(f"Structure-aware (masked text) flip rate: {structaware_flip_rate:.4f}  ({structaware_flips.sum()}/{len(test_df)})")

    # Save qualitative examples where baseline flipped but structure-aware didn't (the interesting cases).
    examples = []
    for i in range(len(test_df)):
        if baseline_flips[i]:
            examples.append(
                {
                    "original": test_df["text"].iloc[i],
                    "paraphrase": para_df["text"].iloc[i],
                    "true_label": ID2LABEL[test_df["label"].iloc[i]],
                    "baseline_pred_orig": ID2LABEL[baseline_preds_orig[i]],
                    "baseline_pred_para": ID2LABEL[baseline_preds_para[i]],
                    "structaware_flipped": bool(structaware_flips[i]),
                }
            )

    result = {
        "baseline_flip_rate": baseline_flip_rate,
        "baseline_n_flipped": int(baseline_flips.sum()),
        "structaware_flip_rate": structaware_flip_rate,
        "structaware_n_flipped": int(structaware_flips.sum()),
        "n_test_examples": len(test_df),
        "note": "structaware flip rate is expected to be near-zero largely by construction, since its input already abstracts away content words -- baseline's flip rate is the primary empirical signal",
    }
    with open(OUTPUT_DIR / "flip_rates.json", "w") as f:
        json.dump(result, f, indent=2)

    examples_df = pd.DataFrame(examples)
    examples_df.to_csv(OUTPUT_DIR / "baseline_flip_examples.csv", index=False)

    print(f"\nSaved to {OUTPUT_DIR}")
    print(f"\nFirst few baseline flip examples:")
    for ex in examples[:3]:
        print(f"  ORIG: {ex['original'][:80]}")
        print(f"  PARA: {ex['paraphrase'][:80]}")
        print(f"  true={ex['true_label']}  pred_orig={ex['baseline_pred_orig']}  pred_para={ex['baseline_pred_para']}")
        print()


if __name__ == "__main__":
    run()
