"""Phase 6: LIME explainability for the fallacy classifiers.

Same LIME approach as src/evaluation/explain.py (toxicity model), extended to
a 13-class transformer instead of a binary classical model. Used specifically
to compare *what* the baseline vs. structure-aware models attend to on the
same underlying example -- a qualitative complement to Phase 4/5's numbers.
"""
from lime.lime_text import LimeTextExplainer

from src.fallacy.data import FALLACY_LABELS
from src.fallacy.evaluate import predict


def build_predict_fn(model, tokenizer, max_length: int = 96):
    def predict_proba(texts):
        _, probs = predict(model, tokenizer, texts, max_length=max_length, batch_size=32)
        return probs

    return predict_proba


def explain(text: str, model, tokenizer, num_features: int = 10, top_labels: int = 1, num_samples: int = 500):
    """top_labels=1 explains only the model's top predicted class for this
    instance -- LIME's standard multi-class usage, since explaining all 13
    classes per example would be both slow and mostly uninformative noise
    for classes the model didn't predict. num_samples=500 (LIME's default is
    5000) -- this is a qualitative check on top of Phase 4/5's statistically
    rigorous numbers, not itself a load-bearing quantitative result, so
    trading some perturbation-sample density for CPU speed is an acceptable
    tradeoff here."""
    explainer = LimeTextExplainer(class_names=FALLACY_LABELS)
    predict_fn = build_predict_fn(model, tokenizer)
    return explainer.explain_instance(text, predict_fn, num_features=num_features, top_labels=top_labels, num_samples=num_samples)
