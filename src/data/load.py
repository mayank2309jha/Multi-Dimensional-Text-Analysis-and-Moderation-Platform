import pandas as pd

from configs import config


def load_raw_data(path=None) -> pd.DataFrame:
    path = path or config.RAW_DATA_PATH
    return pd.read_csv(path)


def clean(df: pd.DataFrame, text_col: str = config.TEXT_COLUMN) -> pd.DataFrame:
    df = df.dropna(subset=[text_col]).copy()
    df = df.drop_duplicates(subset=text_col)
    return df


def filter_by_word_count(df: pd.DataFrame, max_words: int, text_col: str = config.TEXT_COLUMN) -> pd.DataFrame:
    word_count = df[text_col].apply(lambda x: len(str(x).split()))
    return df[word_count < max_words].copy()


def balanced_sample(
    df: pd.DataFrame,
    n_per_class: int,
    label_col: str = config.LABEL_COLUMN,
    negative_label: str = config.NEGATIVE_LABEL,
    random_state: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Sample n_per_class rows from each class, split by the actual label value.

    The original added_RNN.ipynb / added_RNN_2.ipynb split flagged vs. nonflagged
    positionally (df.iloc[:len(df)//2] / df.iloc[len(df)//2:]) instead of by the
    label column, which silently mislabels classes unless the CSV happens to already
    be sorted by label. This filters on the label itself instead, matching what
    added_MNB.ipynb and added_DT_RF_WC.ipynb did correctly.
    """
    flagged = df[df[label_col] != negative_label]
    nonflagged = df[df[label_col] == negative_label]

    n = min(n_per_class, len(flagged), len(nonflagged))
    if n < n_per_class:
        print(f"Warning: requested {n_per_class}/class, only {n} available for the smaller class.")

    sampled = pd.concat(
        [
            flagged.sample(n=n, random_state=random_state),
            nonflagged.sample(n=n, random_state=random_state),
        ],
        ignore_index=True,
    )

    # Shuffle after concatenating. The RNN notebooks fed class-ordered blocks
    # (flagged block, then nonflagged block) straight into Keras'
    # `validation_split=0.2`, which slices an unshuffled tail of the array — so the
    # validation set ended up skewed toward one class. That's the likely root cause
    # of validation accuracy exceeding training accuracy in those notebooks.
    return sampled.sample(frac=1, random_state=random_state).reset_index(drop=True)


def encode_labels(
    df: pd.DataFrame,
    label_col: str = config.LABEL_COLUMN,
    positive_labels=config.POSITIVE_LABELS,
    negative_label: str = config.NEGATIVE_LABEL,
) -> pd.DataFrame:
    df = df.copy()
    mapping = {label: 1 for label in positive_labels}
    mapping[negative_label] = 0
    df[label_col] = df[label_col].map(mapping)
    return df
