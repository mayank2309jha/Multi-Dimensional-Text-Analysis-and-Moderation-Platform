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

from deployment.inference import predict_classical, predict_rnn, predict_transformer
from deployment.model_io import load_model_bundle, load_rnn_bundle, load_transformer_bundle

app = FastAPI(title="Chat Toxicity Detector", version="0.2.0")

DEFAULT_ORDER = ["distilbert", "rnn", "classical"]

_registry: dict = {}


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


@app.on_event("startup")
def _load_models():
    for key, (loader, predictor) in LOADERS.items():
        try:
            loaded, display_name = loader()
            _registry[key] = {
                "loaded": loaded,
                "predict": predictor,
                "name": display_name,
                "available": True,
                "error": None,
            }
        except Exception as e:
            _registry[key] = {
                "loaded": None,
                "predict": predictor,
                "name": key,
                "available": False,
                "error": str(e),
            }


class PredictRequest(BaseModel):
    text: str
    model: Optional[str] = None


class PredictResponse(BaseModel):
    label: str
    toxic_score: Optional[float]
    model: str


@app.get("/models")
def list_models():
    return {
        key: {"available": info["available"], "name": info["name"], "error": info["error"]}
        for key, info in _registry.items()
    }


@app.get("/health")
def health():
    available = [k for k, info in _registry.items() if info["available"]]
    return {"status": "ok", "available_models": available}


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
