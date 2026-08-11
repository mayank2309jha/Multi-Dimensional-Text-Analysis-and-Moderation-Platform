"""Phase 4.5: unsupervised validation of the structure-vs-content hypothesis.

Two independent checks, neither needing any labels for the underlying
technique (labels are only used afterward, to *score* how well the
unsupervised structure recovers the true fallacy categories):

1. Clustering: does the same clustering algorithm applied to raw-text
   embeddings vs. structure-distilled-text embeddings do a better job of
   recovering the true 13 fallacy classes? (Expectation: raw embeddings
   cluster by topic, distilled embeddings cluster closer to fallacy type.)
2. Topic modeling: is any fallacy class confounded with a specific topic in
   this small dataset? If so, a classifier could be learning a topic
   shortcut rather than real fallacy structure -- worth knowing either way.
"""
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from transformers import AutoModel, AutoTokenizer


@torch.no_grad()
def get_embeddings(texts, model_name="distilbert-base-uncased", batch_size=16, max_length=96, device="cpu"):
    """Mean-pooled last-hidden-state embeddings from a generic (not
    fine-tuned) pretrained encoder -- reused as-is, no new dependency."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        summed = (out.last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        mean_pooled = summed / counts
        all_embeddings.append(mean_pooled.cpu().numpy())
    return np.concatenate(all_embeddings, axis=0)


def cluster_and_score(embeddings, true_labels, k, seed=42):
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    cluster_ids = km.fit_predict(embeddings)
    nmi = normalized_mutual_info_score(true_labels, cluster_ids)
    ari = adjusted_rand_score(true_labels, cluster_ids)
    return {"nmi": float(nmi), "ari": float(ari)}, cluster_ids


def tsne_plot(embeddings, true_labels, label_names, output_path, title, seed=42):
    import matplotlib.pyplot as plt

    n_samples = embeddings.shape[0]
    perplexity = min(30, max(5, n_samples // 10))
    coords = TSNE(n_components=2, random_state=seed, perplexity=perplexity, init="pca").fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(9, 8))
    n_classes = len(label_names)
    cmap = plt.get_cmap("tab20", n_classes)
    for class_id in range(n_classes):
        mask = true_labels == class_id
        if mask.sum() == 0:
            continue
        ax.scatter(coords[mask, 0], coords[mask, 1], s=18, color=cmap(class_id), label=label_names[class_id], alpha=0.8)
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def topic_model(texts, n_topics=8, n_top_words=8, seed=42):
    vectorizer = CountVectorizer(max_df=0.9, min_df=2, stop_words="english")
    doc_term = vectorizer.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=seed, max_iter=20)
    doc_topic = lda.fit_transform(doc_term)
    topic_assignments = doc_topic.argmax(axis=1)

    feature_names = vectorizer.get_feature_names_out()
    topics_words = []
    for topic in lda.components_:
        top_idx = topic.argsort()[-n_top_words:][::-1]
        topics_words.append([feature_names[i] for i in top_idx])

    return topic_assignments, topics_words


def topic_fallacy_crosstab(topic_assignments, true_labels, label_names):
    import pandas as pd
    from scipy.stats import chi2_contingency

    df = pd.DataFrame({"topic": topic_assignments, "fallacy": [label_names[label] for label in true_labels]})
    crosstab = pd.crosstab(df["fallacy"], df["topic"])
    chi2, p_value, dof, _ = chi2_contingency(crosstab)
    return crosstab, {"chi2": float(chi2), "p_value": float(p_value), "dof": int(dof)}
