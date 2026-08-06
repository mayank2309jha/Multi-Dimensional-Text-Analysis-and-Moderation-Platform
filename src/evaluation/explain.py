from lime.lime_text import LimeTextExplainer

from src.data.preprocess import preprocess_text

CLASS_NAMES = ["nonflagged", "flagged"]


def build_predict_fn(model, vectorizer):
    if not hasattr(model, "predict_proba"):
        raise ValueError(f"{type(model).__name__} has no predict_proba; LIME needs class probabilities.")

    def predict_proba(texts):
        cleaned = [preprocess_text(t) for t in texts]
        X = vectorizer.transform(cleaned)
        return model.predict_proba(X)

    return predict_proba


def explain(text: str, model, vectorizer, num_features: int = 10):
    explainer = LimeTextExplainer(class_names=CLASS_NAMES)
    predict_fn = build_predict_fn(model, vectorizer)
    return explainer.explain_instance(text, predict_fn, num_features=num_features)
