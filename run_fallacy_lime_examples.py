"""Phase 6: LIME explanations for the fallacy classifiers, baseline vs.
structure-aware, on the same underlying examples -- a qualitative
complement to Phase 4's numbers and Phase 5's flip rates: what tokens does
each model actually attend to?

    python run_fallacy_lime_examples.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from configs import config
from src.fallacy.data import ID2LABEL, load_test
from src.fallacy.evaluate import load_model
from src.fallacy.explain import explain
from src.fallacy.structure import distill_structure, get_nlp

OUTPUT_DIR = config.PROJECT_ROOT / "results" / "fallacy_lime_examples"
N_EXAMPLES = 5


def pick_examples(n: int = N_EXAMPLES):
    df = load_test()
    df = df[df["text"].str.split().str.len().between(6, 25)]
    return df.sample(n, random_state=0)


def is_mask_or_structural(token: str) -> bool:
    return bool(re.match(r"^\[?msk\d*\]?$", token.lower())) or token.lower() in {
        "because",
        "therefore",
        "since",
        "all",
        "some",
        "every",
        "not",
        "no",
        "if",
        "then",
        "so",
    }


def main():
    print("Loading baseline (raw text) model...")
    baseline_model, baseline_tok = load_model(config.PROJECT_ROOT / "models" / "fallacy_distilbert")
    print("Loading structure-aware model...")
    structaware_model, structaware_tok = load_model(config.PROJECT_ROOT / "models" / "fallacy_structaware_seed42")
    nlp = get_nlp()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    baseline_structural_hits = 0
    structaware_structural_hits = 0
    total_top_tokens = 0

    for i, (_, row) in enumerate(pick_examples().iterrows()):
        text = row["text"]
        true_label = ID2LABEL[row["label"]]
        masked_text = distill_structure(text, nlp)

        print(f"\n{'=' * 70}\nExample {i}  (true label: {true_label})")
        print(f"ORIGINAL: {text}")
        print(f"MASKED:   {masked_text}")

        exp_baseline = explain(text, baseline_model, baseline_tok)
        exp_structaware = explain(masked_text, structaware_model, structaware_tok)

        top_label_baseline = exp_baseline.available_labels()[0]
        top_label_struct = exp_structaware.available_labels()[0]

        print(f"\nBaseline predicts: {ID2LABEL[top_label_baseline]}  -- top contributing tokens:")
        for token, weight in exp_baseline.as_list(label=top_label_baseline):
            flag = " [structural]" if is_mask_or_structural(token) else ""
            print(f"  {token:>20s}  {weight:+.4f}{flag}")
            total_top_tokens += 1
            if is_mask_or_structural(token):
                baseline_structural_hits += 1

        print(f"\nStructure-aware predicts: {ID2LABEL[top_label_struct]}  -- top contributing tokens:")
        for token, weight in exp_structaware.as_list(label=top_label_struct):
            flag = " [structural]" if is_mask_or_structural(token) else ""
            print(f"  {token:>20s}  {weight:+.4f}{flag}")
            if is_mask_or_structural(token):
                structaware_structural_hits += 1

        exp_baseline.save_to_file(OUTPUT_DIR / f"example_{i}_baseline.html")
        exp_structaware.save_to_file(OUTPUT_DIR / f"example_{i}_structaware.html")

    print(f"\n{'=' * 70}")
    print(f"Baseline top-token structural-word hit rate:       {baseline_structural_hits}/{total_top_tokens}")
    print(f"Structure-aware top-token structural-word hit rate: {structaware_structural_hits}/{total_top_tokens}")
    print(f"Saved HTML explanations to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
