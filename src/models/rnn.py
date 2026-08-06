"""SimpleRNN baseline.

Not run as part of Stage 1/2 — kept here, fixed, for when TensorFlow is
available (it isn't installed in this environment; see requirements.txt).

Fixes vs. the original added_RNN.ipynb / added_RNN_2.ipynb:
  - Input data must already be class-balanced AND shuffled (see
    src/data/load.balanced_sample) — the notebooks fed class-ordered blocks
    into `validation_split`, which slices an unshuffled tail and produced a
    validation set skewed toward one class. That's the likely cause of
    validation accuracy exceeding training accuracy in the original runs.
  - The final SimpleRNN layer no longer uses return_sequences=True. The
    original stacked all three RNN layers with return_sequences=True,
    including the last one feeding into Dense(1) — that makes the model
    predict one value per token instead of one per message. The last
    recurrent layer should return a single pooled vector per sequence.
  - `history.history` is the only source of truth for reported accuracy/loss.
    The original added_RNN.ipynb had a cell that manually typed in
    accuracy/val_accuracy numbers after the real `history` object was lost —
    never do that; if training needs to be re-run, re-run it and log the
    real values.
"""

try:
    from keras.layers import Dense, Dropout, Embedding, SimpleRNN
    from keras.models import Sequential
    from keras.preprocessing.text import Tokenizer
    from keras.utils import pad_sequences

    HAS_KERAS = True
except ImportError:
    HAS_KERAS = False

from configs import config


def build_sequences(texts, oov_token: str = "<nothing>"):
    tokenizer = Tokenizer(oov_token=oov_token)
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    sequences = pad_sequences(sequences, padding="post")
    return tokenizer, sequences


def build_model(vocab_size: int, max_sequence_length: int, embedding_dim: int = 32):
    model = Sequential(
        [
            Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_sequence_length),
            SimpleRNN(64, return_sequences=True),
            Dropout(0.1),
            SimpleRNN(64, return_sequences=True),
            Dropout(0.1),
            SimpleRNN(64),  # last recurrent layer: pooled output, not per-token
            Dropout(0.1),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def train(df, text_col: str = config.TEXT_COLUMN, label_col: str = config.LABEL_COLUMN, epochs: int = 7):
    if not HAS_KERAS:
        raise ImportError(
            "TensorFlow/Keras not installed. On Apple Silicon: "
            "`pip install tensorflow-macos tensorflow-metal`. Elsewhere: `pip install tensorflow`."
        )

    tokenizer, sequences = build_sequences(df[text_col])
    max_len = sequences.shape[1]
    model = build_model(len(tokenizer.word_index) + 1, max_len)

    # df must already be balanced_sample()'d (shuffled) before this point.
    history = model.fit(sequences, df[label_col], epochs=epochs, validation_split=0.2, shuffle=True)

    return model, tokenizer, history.history
