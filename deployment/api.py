"""FastAPI inference service — serves whichever trained models are available.

Run locally:
    uvicorn deployment.api:app --reload --port 8000

Each model loads independently at startup; one failing (missing file, missing
dependency) doesn't take the others down. GET /models shows what's available.
POST /predict optionally takes {"model": "distilbert"|"rnn"|"classical"} to pick
one explicitly; otherwise it uses the first available in DEFAULT_ORDER.
"""
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from deployment.inference import (
    predict_classical,
    predict_fallacy_baseline,
    predict_fallacy_structaware,
    predict_rnn,
    predict_transformer,
)
from deployment.model_io import (
    FALLACY_BASELINE_DIR,
    FALLACY_STRUCTAWARE_DIR,
    load_fallacy_bundle,
    load_model_bundle,
    load_rnn_bundle,
    load_transformer_bundle,
)

app = FastAPI(title="Chat Toxicity Detector", version="0.2.0")

DEFAULT_ORDER = ["distilbert", "rnn", "classical"]
FALLACY_DEFAULT_ORDER = ["fallacy_baseline", "fallacy_structaware"]

_registry: dict = {}
_fallacy_registry: dict = {}


def _load_classical():
    model, vectorizer, name = load_model_bundle()
    return (model, vectorizer), name


def _load_distilbert():
    model, tokenizer = load_transformer_bundle()
    return (model, tokenizer), "distilbert-base-uncased (fine-tuned)"


def _load_rnn():
    model, vectorize_layer = load_rnn_bundle()
    return (model, vectorize_layer), "simple_rnn"


LOADERS = {
    "classical": (_load_classical, predict_classical),
    "distilbert": (_load_distilbert, predict_transformer),
    "rnn": (_load_rnn, predict_rnn),
}


def _load_fallacy_baseline():
    model, tokenizer = load_fallacy_bundle(FALLACY_BASELINE_DIR)
    return (model, tokenizer), "distilbert-base-uncased (fallacy, raw text)"


def _load_fallacy_structaware():
    model, tokenizer = load_fallacy_bundle(FALLACY_STRUCTAWARE_DIR)
    return (model, tokenizer), "distilbert-base-uncased (fallacy, structure-distilled)"


FALLACY_LOADERS = {
    "fallacy_baseline": (_load_fallacy_baseline, predict_fallacy_baseline),
    "fallacy_structaware": (_load_fallacy_structaware, predict_fallacy_structaware),
}


def _populate_registry(registry: dict, loaders: dict):
    for key, (loader, predictor) in loaders.items():
        try:
            loaded, display_name = loader()
            registry[key] = {
                "loaded": loaded,
                "predict": predictor,
                "name": display_name,
                "available": True,
                "error": None,
            }
        except Exception as e:
            registry[key] = {
                "loaded": None,
                "predict": predictor,
                "name": key,
                "available": False,
                "error": str(e),
            }


@app.on_event("startup")
def _load_models():
    _populate_registry(_registry, LOADERS)
    _populate_registry(_fallacy_registry, FALLACY_LOADERS)


class PredictRequest(BaseModel):
    text: str
    model: Optional[str] = None


class PredictResponse(BaseModel):
    label: str
    toxic_score: Optional[float] = None
    model: str


class FallacyScore(BaseModel):
    label: str
    score: float


class FallacyPredictResponse(BaseModel):
    label: str
    confidence: float
    top_3: list[FallacyScore]
    model: str
    masked_text: Optional[str] = None


@app.get("/models")
def list_models():
    return {
        key: {"available": info["available"], "name": info["name"], "error": info["error"]}
        for key, info in _registry.items()
    }


@app.get("/fallacy/models")
def list_fallacy_models():
    return {
        key: {"available": info["available"], "name": info["name"], "error": info["error"]}
        for key, info in _fallacy_registry.items()
    }


@app.get("/health")
def health():
    available = [k for k, info in _registry.items() if info["available"]]
    fallacy_available = [k for k, info in _fallacy_registry.items() if info["available"]]
    return {"status": "ok", "available_models": available, "available_fallacy_models": fallacy_available}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    if not req.text.strip():
        raise HTTPException(422, "text must not be empty.")

    key = req.model
    if key is None:
        key = next((k for k in DEFAULT_ORDER if _registry.get(k, {}).get("available")), None)
    if key is None or key not in _registry:
        raise HTTPException(503, f"No model available. Known keys: {list(LOADERS)}")

    info = _registry[key]
    if not info["available"]:
        raise HTTPException(503, f"Model '{key}' failed to load: {info['error']}")

    return info["predict"](req.text, info["loaded"], info["name"])


@app.post("/fallacy/predict", response_model=FallacyPredictResponse)
def predict_fallacy_endpoint(req: PredictRequest):
    """Separate endpoint, not a mode of /predict: the fallacy task is 13-way
    multi-class with a genuinely different response shape (confidence +
    top-3, no single "toxic_score" concept), not a variant of toxicity
    scoring. req.model picks "fallacy_baseline" (higher accuracy) or
    "fallacy_structaware" (far more robust to paraphrasing, see
    DEVELOPER_GUIDE.md §26) -- defaults to baseline if unspecified."""
    if not req.text.strip():
        raise HTTPException(422, "text must not be empty.")

    key = req.model
    if key is None:
        key = next((k for k in FALLACY_DEFAULT_ORDER if _fallacy_registry.get(k, {}).get("available")), None)
    if key is None or key not in _fallacy_registry:
        raise HTTPException(503, f"No fallacy model available. Known keys: {list(FALLACY_LOADERS)}")

    info = _fallacy_registry[key]
    if not info["available"]:
        raise HTTPException(503, f"Fallacy model '{key}' failed to load: {info['error']}")

    return info["predict"](req.text, info["loaded"], info["name"])
