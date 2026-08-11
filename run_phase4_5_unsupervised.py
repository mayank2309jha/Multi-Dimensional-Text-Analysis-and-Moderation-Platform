"""Phase 4.5: unsupervised clustering + topic-confound analysis.

    python run_phase4_5_unsupervised.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from configs import config
from src.fallacy.data import FALLACY_LABELS, load_test, load_train
from src.fallacy.unsupervised import cluster_and_score, get_embeddings, topic_fallacy_crosstab, topic_model, tsne_plot

OUTPUT_DIR = config.PROJECT_ROOT / "results" / "fallacy_unsupervised"


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    test_df = load_test()
    structaware_test_df = pd.read_csv(config.DATA_DIR / "fallacy" / "test_structaware.csv")
    y_true = test_df["label"].values
    k = len(FALLACY_LABELS)

    print("Embedding raw text...")
    raw_emb = get_embeddings(test_df["text"].tolist())
    print("Embedding structure-distilled text...")
    struct_emb = get_embeddings(structaware_test_df["text"].tolist())

    raw_scores, raw_clusters = cluster_and_score(raw_emb, y_true, k)
    struct_scores, struct_clusters = cluster_and_score(struct_emb, y_true, k)

    print(f"\nRaw-text clustering vs. true fallacy labels:      NMI={raw_scores['nmi']:.4f}  ARI={raw_scores['ari']:.4f}")
    print(f"Structure-distilled clustering vs. true labels:    NMI={struct_scores['nmi']:.4f}  ARI={struct_scores['ari']:.4f}")

    tsne_plot(raw_emb, y_true, FALLACY_LABELS, OUTPUT_DIR / "tsne_raw.png", "Raw-text embeddings, colored by true fallacy type")
    tsne_plot(struct_emb, y_true, FALLACY_LABELS, OUTPUT_DIR / "tsne_structaware.png", "Structure-distilled embeddings, colored by true fallacy type")

    print("\nTopic modeling (raw train text) for topic-fallacy confound check...")
    train_df = load_train()
    topic_assignments, topics_words = topic_model(train_df["text"].tolist(), n_topics=8)
    crosstab, chi2_result = topic_fallacy_crosstab(topic_assignments, train_df["label"].values, FALLACY_LABELS)
    crosstab.to_csv(OUTPUT_DIR / "topic_fallacy_crosstab.csv")

    print(f"Chi-square test (topic x fallacy independence): chi2={chi2_result['chi2']:.2f}  p={chi2_result['p_value']:.4f}")
    if chi2_result["p_value"] < 0.05:
        print("  -> statistically significant association between topic and fallacy type in this dataset (possible confound)")
    else:
        print("  -> no significant topic-fallacy association detected")

    for i, words in enumerate(topics_words):
        print(f"  Topic {i}: {', '.join(words)}")

    result = {
        "clustering": {"raw_text": raw_scores, "structure_distilled": struct_scores},
        "topic_confound_check": chi2_result,
        "topics": {f"topic_{i}": words for i, words in enumerate(topics_words)},
    }
    with open(OUTPUT_DIR / "phase4_5_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {OUTPUT_DIR}")


if __name__ == "__main__":
    run()
