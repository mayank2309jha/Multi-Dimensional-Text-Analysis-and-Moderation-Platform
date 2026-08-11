import math

from src.data.preprocess import preprocess_text

LABELS = {0: "nonflagged", 1: "flagged"}


def _sklearn_score(model, X) -> float | None:
    """Toxic-class score in [0, 1] where available.

    LinearSVC/SGDClassifier have no predict_proba; their decision_function
    output is sigmoid-normalized as an approximation, not a calibrated
    probability. Models without either (rare) return None.
    """
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(X)[0, 1])
    if hasattr(model, "decision_function"):
        raw = float(model.decision_function(X)[0])
        return 1 / (1 + math.exp(-raw))
    return None


def predict_classical(text: str, loaded, model_name: str) -> dict:
    model, vectorizer = loaded
    cleaned = preprocess_text(text)
    X = vectorizer.transform([cleaned])
    pred = int(model.predict(X)[0])
    return {"label": LABELS[pred], "toxic_score": _sklearn_score(model, X), "model": model_name}


def predict_transformer(text: str, loaded, model_name: str) -> dict:
    import torch

    model, tokenizer = loaded
    inputs = tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    pred = int(probs.argmax())
    return {"label": LABELS[pred], "toxic_score": float(probs[1]), "model": model_name}


def predict_rnn(text: str, loaded, model_name: str) -> dict:
    model, vectorize_layer = loaded
    X = vectorize_layer([text]).numpy()
    toxic_score = float(model.predict(X, verbose=0)[0, 0])
    return {"label": LABELS[int(toxic_score > 0.5)], "toxic_score": toxic_score, "model": model_name}


def predict_fallacy_baseline(text: str, loaded, model_name: str) -> dict:
    from src.fallacy.data import ID2LABEL
    from src.fallacy.evaluate import predict as fallacy_predict

    model, tokenizer = loaded
    preds, probs = fallacy_predict(model, tokenizer, [text])
    pred = int(preds[0])
    top3_idx = probs[0].argsort()[-3:][::-1]
    return {
        "label": ID2LABEL[pred],
        "confidence": float(probs[0][pred]),
        "top_3": [{"label": ID2LABEL[int(i)], "score": float(probs[0][i])} for i in top3_idx],
        "model": model_name,
    }


def predict_fallacy_structaware(text: str, loaded, model_name: str) -> dict:
    """Structure-aware model's input at inference time is always the
    structure-distilled form, never raw text -- see DEVELOPER_GUIDE.md §26
    on why the paraphrase-invariance test is fair only when both models are
    evaluated on the input each was actually trained on."""
    from src.fallacy.structure import distill_structure

    masked_text = distill_structure(text)
    result = predict_fallacy_baseline(masked_text, loaded, model_name)
    result["masked_text"] = masked_text
    return result
