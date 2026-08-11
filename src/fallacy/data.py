"""LOGIC dataset loading for fallacy classification.

Source: Jin et al. 2022, "Logical Fallacy Detection" (Findings of EMNLP 2022),
data from https://github.com/causalNLP/logical-fallacy. `source_article` is the
argument text, `updated_label` is one of 13 fallacy types (single-label,
not multi-label -- one fallacy per example in this dataset).
"""
from pathlib import Path

import pandas as pd

from configs import config

FALLACY_DATA_DIR = config.DATA_DIR / "fallacy"

TEXT_COLUMN = "source_article"
LABEL_COLUMN = "updated_label"

FALLACY_LABELS = sorted(
    [
        "faulty generalization",
        "ad hominem",
        "false causality",
        "ad populum",
        "circular reasoning",
        "appeal to emotion",
        "fallacy of logic",
        "fallacy of relevance",
        "intentional",
        "false dilemma",
        "fallacy of credibility",
        "fallacy of extension",
        "equivocation",
    ]
)
LABEL2ID = {label: i for i, label in enumerate(FALLACY_LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


def _load_split(filename: str, label_column: str = LABEL_COLUMN) -> pd.DataFrame:
    df = pd.read_csv(FALLACY_DATA_DIR / filename)
    df = df[[TEXT_COLUMN, label_column]].dropna()
    df = df[df[label_column].isin(LABEL2ID)]
    df["label"] = df[label_column].map(LABEL2ID)
    df = df.rename(columns={TEXT_COLUMN: "text"})[["text", "label"]].reset_index(drop=True)
    return df


def load_train() -> pd.DataFrame:
    return _load_split("edu_train.csv")


def load_dev() -> pd.DataFrame:
    return _load_split("edu_dev.csv")


def load_test() -> pd.DataFrame:
    return _load_split("edu_test.csv")


def load_climate_test() -> pd.DataFrame:
    """Out-of-domain challenge set (LogicClimate) -- climate change claims, not quiz sentences."""
    return _load_split("climate_test.csv", label_column="logical_fallacies")
