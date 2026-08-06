import re

import nltk
import pandas as pd
import contractions
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

from configs import config

_NLTK_RESOURCES = ("punkt_tab", "punkt", "stopwords", "wordnet", "omw-1.4")

_stopwords = None
_stemmer = PorterStemmer()
_lemmatizer = WordNetLemmatizer()
_nltk_ready = False


def ensure_nltk_data():
    global _nltk_ready
    if _nltk_ready:
        return
    for name in _NLTK_RESOURCES:
        nltk.download(name, quiet=True)
    _nltk_ready = True


def get_stopwords():
    global _stopwords
    if _stopwords is None:
        ensure_nltk_data()
        _stopwords = set(stopwords.words("english"))
    return _stopwords


def preprocess_text(text) -> str:
    if pd.isna(text) or not str(text).strip():
        return ""

    text = str(text).lower()
    text = re.sub(r"[^\w\s,]", "", text)
    text = re.sub(r"\d", "", text)
    text = "".join(ch for ch in text if ord(ch) < 128)
    text = contractions.fix(text)

    words = word_tokenize(text)
    sw = get_stopwords()
    words = [w for w in words if w not in sw]
    words = [_stemmer.stem(_lemmatizer.lemmatize(w)) for w in words]

    return " ".join(words)


def preprocess_dataframe(df: pd.DataFrame, text_col: str = config.TEXT_COLUMN) -> pd.DataFrame:
    ensure_nltk_data()
    df = df.copy()
    df[text_col] = df[text_col].apply(preprocess_text)
    return df
