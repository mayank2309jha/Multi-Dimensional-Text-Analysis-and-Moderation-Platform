import json

import joblib

from configs import config

MODEL_DIR = config.PROJECT_ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
DEFAULT_BUNDLE_PATH = MODEL_DIR / "model_bundle.joblib"
DISTILBERT_DIR = MODEL_DIR / "distilbert"
RNN_MODEL_PATH = MODEL_DIR / "rnn" / "model.keras"
RNN_VOCAB_PATH = MODEL_DIR / "rnn" / "vocabulary.json"


def save_model_bundle(model, vectorizer, model_name: str, path=None):
    path = path or DEFAULT_BUNDLE_PATH
    joblib.dump({"model": model, "vectorizer": vectorizer, "model_name": model_name}, path)
    return path


def load_model_bundle(path=None):
    path = path or DEFAULT_BUNDLE_PATH
    bundle = joblib.load(path)
    return bundle["model"], bundle["vectorizer"], bundle["model_name"]


def load_transformer_bundle(path=None):
    path = path or DISTILBERT_DIR
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — download the fine-tuned model from Kaggle first.")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()
    return model, tokenizer


def load_rnn_bundle(model_path=None, vocab_path=None):
    model_path = model_path or RNN_MODEL_PATH
    vocab_path = vocab_path or RNN_VOCAB_PATH

    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found — download the trained model from Kaggle first.")
    if not vocab_path.exists():
        raise FileNotFoundError(
            f"{vocab_path} missing. The saved RNN model has no accompanying vocabulary, so raw "
            "text can't be vectorized to match what it was trained on. Re-run "
            "kaggle/toxic_chat_rnn_finetune.ipynb through the tokenize/split cell (same "
            "RANDOM_SEED reproduces the identical vocabulary without retraining), add a cell "
            "that saves vectorize_layer.get_vocabulary() to vocabulary.json, and download it "
            "alongside model.keras."
        )

    import tensorflow as tf

    model = tf.keras.models.load_model(model_path)
    vocabulary = json.loads(vocab_path.read_text())
    vectorize_layer = tf.keras.layers.TextVectorization(
        output_mode="int",
        output_sequence_length=model.input_shape[1],
        vocabulary=vocabulary,
    )
    return model, vectorize_layer
