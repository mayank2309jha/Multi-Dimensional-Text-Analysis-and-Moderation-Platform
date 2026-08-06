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
