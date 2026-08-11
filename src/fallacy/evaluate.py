"""Evaluation utilities for fallacy classifiers: confusion matrix, per-class
metrics, calibration (ECE + reliability diagram), OOD transfer eval.

Kept separate from train.py's compute_metrics (which only needs aggregate
numbers during training) -- this module produces the artifacts (plots, CSVs)
used in the writeup/report.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.fallacy.data import FALLACY_LABELS, ID2LABEL


def load_model(model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def predict(model, tokenizer, texts, max_length=96, batch_size=16, device="cpu"):
    model = model.to(device)
    all_logits = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits
        all_logits.append(logits.cpu())
    logits = torch.cat(all_logits, dim=0)
    probs = torch.softmax(logits, dim=-1).numpy()
    preds = probs.argmax(axis=-1)
    return preds, probs


def confusion_matrix_report(y_true, y_pred, labels, output_dir, prefix="test"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Fallacy classifier confusion matrix ({prefix})")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_dir / f"{prefix}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    report = classification_report(y_true, y_pred, labels=range(len(labels)), target_names=labels, zero_division=0, output_dict=True)
    with open(output_dir / f"{prefix}_classification_report.json", "w") as f:
        json.dump(report, f, indent=2)

    report_df = pd.DataFrame(report).T
    report_df.to_csv(output_dir / f"{prefix}_classification_report.csv")
    return report


def expected_calibration_error(probs, y_true, n_bins=10):
    """ECE: weighted average gap between confidence and accuracy across confidence bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_stats = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidences > lo) & (confidences <= hi)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            acc_in_bin = float(accuracies[in_bin].mean())
            conf_in_bin = float(confidences[in_bin].mean())
            ece += np.abs(conf_in_bin - acc_in_bin) * prop_in_bin
            bin_stats.append({"bin_range": f"{lo:.1f}-{hi:.1f}", "accuracy": acc_in_bin, "confidence": conf_in_bin, "count": int(in_bin.sum())})
    return float(ece), bin_stats


def reliability_diagram(probs, y_true, output_dir, prefix="test", n_bins=10):
    output_dir = Path(output_dir)
    ece, bin_stats = expected_calibration_error(probs, y_true, n_bins)

    fig, ax = plt.subplots(figsize=(6, 6))
    if bin_stats:
        confidences = [b["confidence"] for b in bin_stats]
        accuracies = [b["accuracy"] for b in bin_stats]
        ax.bar(confidences, accuracies, width=0.08, alpha=0.7, edgecolor="black", label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability diagram ({prefix}) -- ECE={ece:.3f}")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_dir / f"{prefix}_reliability_diagram.png", dpi=150)
    plt.close(fig)

    with open(output_dir / f"{prefix}_calibration.json", "w") as f:
        json.dump({"ece": ece, "bins": bin_stats}, f, indent=2)
    return ece


def evaluate_split(model, tokenizer, df, output_dir, prefix, device="cpu"):
    preds, probs = predict(model, tokenizer, df["text"].tolist(), device=device)
    y_true = df["label"].values

    report = confusion_matrix_report(y_true, preds, FALLACY_LABELS, output_dir, prefix)
    ece = reliability_diagram(probs, y_true, output_dir, prefix)

    print(f"\n[{prefix}] accuracy={report['accuracy']:.4f}  macro F1={report['macro avg']['f1-score']:.4f}  ECE={ece:.4f}")
    return report, ece, preds, probs
