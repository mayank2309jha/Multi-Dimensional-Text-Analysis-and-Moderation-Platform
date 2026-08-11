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
from src.data.preprocess import ensure_nltk_data

API_URL = os.environ.get("API_URL", "").rstrip("/")

if not API_URL:
    ensure_nltk_data()

MODEL_OPTIONS = {
    "distilbert": ("distilbert-base-uncased (fine-tuned)", load_transformer_bundle, predict_transformer),
    "rnn": ("simple_rnn", load_rnn_bundle, predict_rnn),
    "classical": (None, load_model_bundle, predict_classical),
}

FALLACY_MODEL_OPTIONS = {
    "fallacy_baseline": (
        "distilbert (fallacy, raw text)",
        lambda: load_fallacy_bundle(FALLACY_BASELINE_DIR),
        predict_fallacy_baseline,
    ),
    "fallacy_structaware": (
        "distilbert (fallacy, structure-distilled)",
        lambda: load_fallacy_bundle(FALLACY_STRUCTAWARE_DIR),
        predict_fallacy_structaware,
    ),
}

st.set_page_config(page_title="Chat Toxicity Detector", page_icon="🛡️")
st.title("Chat Toxicity Detector")


@st.cache_resource
def _load(key):
    display_name, loader, _ = MODEL_OPTIONS[key]
    if key == "classical":
        model, vectorizer, name = loader()
        return (model, vectorizer), name
    return loader(), display_name


@st.cache_resource
def _load_fallacy(key):
    display_name, loader, _ = FALLACY_MODEL_OPTIONS[key]
    return loader(), display_name


def _available_locally(options, loader_fn):
    available = []
    for key in options:
        try:
            loaded = loader_fn(key)
            available.append((key, loaded))
        except Exception:
            continue
    return available


tab_toxicity, tab_fallacy = st.tabs(["Toxicity Moderation", "Logical Fallacy Detection"])

with tab_toxicity:
    st.caption("Paste a livestream chat message to check if it would likely be flagged by moderators.")

    if API_URL:
        try:
            models_resp = requests.get(f"{API_URL}/models", timeout=10).json()
            choices = [k for k, v in models_resp.items() if v["available"]]
        except Exception as e:
            st.error(f"Couldn't reach API at {API_URL}: {e}")
            choices = []
    else:
        local_models = dict(_available_locally(MODEL_OPTIONS, _load))
        choices = list(local_models.keys())

    if not choices:
        st.warning(
            "No trained models available. Run `python main.py` for the classical model, "
            "or download the DistilBERT/RNN output from Kaggle into `models/`."
        )
    else:
        model_key = st.selectbox("Model", choices, index=0, key="toxicity_model")
        text = st.text_area("Message", height=100, placeholder="type a chat message...", key="toxicity_text")

        if st.button("Check", type="primary", key="toxicity_check") and text.strip():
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

with tab_fallacy:
    st.caption(
        "Paste an argument or claim to classify its logical fallacy type. "
        "'Raw text' is more accurate; 'structure-distilled' is far more robust to paraphrasing "
        "but loses some accuracy — see DEVELOPER_GUIDE.md §21-26 for the full comparison."
    )

    if API_URL:
        try:
            fmodels_resp = requests.get(f"{API_URL}/fallacy/models", timeout=10).json()
            fchoices = [k for k, v in fmodels_resp.items() if v["available"]]
        except Exception as e:
            st.error(f"Couldn't reach API at {API_URL}: {e}")
            fchoices = []
    else:
        local_fallacy_models = dict(_available_locally(FALLACY_MODEL_OPTIONS, _load_fallacy))
        fchoices = list(local_fallacy_models.keys())

    if not fchoices:
        st.warning("No fallacy models available. Run `python train_fallacy.py` (and the structure-aware variant) first.")
    else:
        fmodel_key = st.selectbox("Model", fchoices, index=0, key="fallacy_model")
        ftext = st.text_area("Argument or claim", height=100, placeholder="e.g. \"Everyone believes this, so it must be true.\"", key="fallacy_text")

        if st.button("Classify", type="primary", key="fallacy_check") and ftext.strip():
            fresult = None
            try:
                if API_URL:
                    resp = requests.post(
                        f"{API_URL}/fallacy/predict", json={"text": ftext, "model": fmodel_key}, timeout=10
                    )
                    resp.raise_for_status()
                    fresult = resp.json()
                else:
                    loaded, display_name = local_fallacy_models[fmodel_key]
                    _, _, predictor = FALLACY_MODEL_OPTIONS[fmodel_key]
                    fresult = predictor(ftext, loaded, display_name)
            except Exception as e:
                st.error(f"Prediction failed: {e}")

            if fresult:
                st.info(f"**{fresult['label']}** (model: {fresult['model']})")
                st.metric("Confidence", f"{fresult['confidence']:.2f}")
                st.write("Top 3:")
                for item in fresult["top_3"]:
                    st.write(f"- {item['label']}: {item['score']:.2f}")
                if fresult.get("masked_text"):
                    st.caption(f"What the structure-aware model actually saw: `{fresult['masked_text']}`")
