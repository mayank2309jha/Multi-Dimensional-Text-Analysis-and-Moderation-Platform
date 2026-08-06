"""Streamlit demo UI.

Run locally:
    streamlit run deployment/streamlit_app.py

By default it loads whichever trained models are available directly (in-process)
— this is what a single free HF Space should do. Set the API_URL env var (e.g.
http://localhost:8000) to instead call the FastAPI service over HTTP.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
import streamlit as st

from deployment.inference import predict_classical, predict_rnn, predict_transformer
from deployment.model_io import load_model_bundle, load_rnn_bundle, load_transformer_bundle
from src.data.preprocess import ensure_nltk_data

API_URL = os.environ.get("API_URL", "").rstrip("/")

if not API_URL:
    ensure_nltk_data()

MODEL_OPTIONS = {
    "distilbert": ("distilbert-base-uncased (fine-tuned)", load_transformer_bundle, predict_transformer),
    "rnn": ("simple_rnn", load_rnn_bundle, predict_rnn),
    "classical": (None, load_model_bundle, predict_classical),
}

st.set_page_config(page_title="Chat Toxicity Detector", page_icon="🛡️")
st.title("Chat Toxicity Detector")
st.caption("Paste a livestream chat message to check if it would likely be flagged by moderators.")


@st.cache_resource
def _load(key):
    _, loader, _ = MODEL_OPTIONS[key]
    if key == "classical":
        model, vectorizer, name = loader()
        return (model, vectorizer), name
    return loader()


def _available_locally():
    available = []
    for key in MODEL_OPTIONS:
        try:
            loaded = _load(key)
            available.append((key, loaded))
        except Exception:
            continue
    return available


if API_URL:
    try:
        models_resp = requests.get(f"{API_URL}/models", timeout=10).json()
        choices = [k for k, v in models_resp.items() if v["available"]]
    except Exception as e:
        st.error(f"Couldn't reach API at {API_URL}: {e}")
        choices = []
else:
    local_models = dict(_available_locally())
    choices = list(local_models.keys())

if not choices:
    st.warning(
        "No trained models available. Run `python main.py` for the classical model, "
        "or download the DistilBERT/RNN output from Kaggle into `models/`."
    )
else:
    model_key = st.selectbox("Model", choices, index=0)
    text = st.text_area("Message", height=100, placeholder="type a chat message...")

    if st.button("Check", type="primary") and text.strip():
        result = None
        try:
            if API_URL:
                resp = requests.post(
                    f"{API_URL}/predict", json={"text": text, "model": model_key}, timeout=10
                )
                resp.raise_for_status()
                result = resp.json()
            else:
                loaded, display_name = local_models[model_key]
                _, _, predictor = MODEL_OPTIONS[model_key]
                result = predictor(text, loaded, display_name)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

        if result:
            if result["label"] == "flagged":
                st.error(f"⚠️ Likely flagged (model: {result['model']})")
            else:
                st.success(f"✅ Likely fine (model: {result['model']})")
            if result.get("toxic_score") is not None:
                st.metric("Toxicity score", f"{result['toxic_score']:.2f}")
