# Toxicity / Moderation Detection (Twitch/YouTube live chat)

Binary classification of livestream chat messages as flagged (deleted/hidden by
moderators) vs. nonflagged, on the ~7.7M-row Kaggle "Sensai" dataset.

## Setup

```bash
pip install -r requirements.txt
```

Place the raw dataset at `data/combined_data.csv` (columns: `body`, `label`).

## Run

```bash
python main.py
# or, for a faster first pass:
python main.py --sample-per-class 20000 --tfidf-features 2000
```

Results (accuracy/precision/recall/F1/train+predict time/5-fold CV F1) are printed
and saved to `results/baseline_results.csv`.

## Results (real data, 200k rows, 100k/class)

Classical vs. deep learning vs. transformer, built by `scripts/build_comparison_table.py`
(`results/comparison_table.csv`):

| model | family | accuracy | precision | recall | f1 | params |
|---|---|---|---|---|---|---|
| **distilbert** | transformer | 0.676 | 0.749 | 0.531 | **0.621** | 66M |
| logistic_regression | classical | 0.621 | 0.726 | 0.390 | 0.507 | ~5k TF-IDF features |
| linear_svm | classical | 0.620 | 0.727 | 0.383 | 0.502 | ~5k TF-IDF features |
| multinomial_nb | classical | 0.604 | 0.768 | 0.299 | 0.430 | ~5k TF-IDF features |
| lightgbm | classical | 0.593 | 0.741 | 0.285 | 0.412 | ~5k TF-IDF features |
| sgd_svm | classical | 0.583 | 0.747 | 0.250 | 0.374 | ~5k TF-IDF features |
| xgboost | classical | 0.583 | 0.754 | 0.248 | 0.373 | ~5k TF-IDF features |
| random_forest | classical | 0.548 | 0.784 | 0.132 | 0.226 | ~5k TF-IDF features |
| decision_tree | classical | 0.503 | 0.691 | 0.011 | 0.022 | ~5k TF-IDF features |
| simple_rnn | deep_learning | 0.646 | 0.708 | 0.499 | 0.585 | n/a |
| majority_baseline | classical | 0.500 | 0.000 | 0.000 | 0.000 | — |

Full ranking is exactly the expected capacity order: **DistilBERT > SimpleRNN >
Logistic Regression**. DistilBERT is the real best model — +5.5pp accuracy and
+0.11 F1 over the best classical model, driven mostly by recall (0.531 vs 0.390).
`deployment/` serves whichever of the three is available, defaulting to DistilBERT
(see `deployment/README.md`) — RNN currently excluded at runtime because its saved
model has no accompanying vocabulary; fix is one cell in the Kaggle notebook.

The RNN's training history (`results/rnn_history.json`) is worth a look on its own:
training accuracy climbs to 88% by epoch 6 while validation accuracy oscillates
between 49% and 65% and validation loss *increases* after epoch 3 — textbook
overfitting. That's actually a useful confirmation of the earlier fix: the
*original* buggy notebook reported validation accuracy exceeding training accuracy,
which we traced to an unshuffled class-ordered split feeding Keras'
`validation_split`. Now that it's fixed, the model shows the overfitting pattern
you'd normally expect instead — which is itself evidence the original ~85%
"validation accuracy" was measuring a broken split, not real generalization.

Logistic Regression remains the best *classical* model. Decision Tree and Random
Forest collapse toward the majority class — their hyperparameters
(`min_samples_split=6000`/`5300`) were carried over from the original notebooks,
which (per `notebooks_archive/`) likely tuned them against FastText embeddings
rather than TF-IDF due to a variable-reuse bug, so they don't transfer to this
corrected pipeline.

LIME explanations for a few real predictions are in `results/lime_examples/`
(`scripts/run_lime_examples.py`). One finding worth noting, and part of why even
DistilBERT tops out at 68% rather than the 85%+ hoped for: several randomly-sampled
"flagged" messages aren't toxic language at all (e.g. `"Te quiero mucho Hina"`) —
"flagged" here means any moderator action (deleted/hidden), not just toxicity, so
there's no lexical signal at all for spam/off-topic/policy-based removals. That's a
structural ceiling on accuracy given the label definition, not just a modeling gap.

## Structure

```
main.py                  # orchestrates the full baseline pipeline
configs/config.py         # paths, sample sizes, seeds, hyperparameters
src/data/load.py          # load, clean, class-balanced sample, label-encode
src/data/preprocess.py    # text cleaning, tokenization, stopwords, stem+lemmatize
src/features/vectorizers.py  # TF-IDF / Count / Hashing vectorizers
src/models/classical.py   # LR, MultinomialNB (tuned), DT, RF, LinearSVC, SGD-SVM, XGBoost, LightGBM
src/models/rnn.py         # SimpleRNN baseline (needs TensorFlow; run via kaggle/toxic_chat_rnn_finetune.ipynb)
src/models/transformer.py # DistilBERT fine-tuning (HF Trainer); run locally or via kaggle/toxic_chat_distilbert_finetune.ipynb
src/evaluation/metrics.py # majority baseline, stratified CV, results table
src/evaluation/explain.py # LIME explanations for the classical model
deployment/               # FastAPI + Streamlit serving (see deployment/README.md)
kaggle/                   # notebooks for GPU-bound runs (DistilBERT, RNN)
notebooks_archive/        # original exploratory notebooks, kept for reference
```

## Known fixes vs. the original notebooks

- `MultinomialNB` alpha is grid-searched over `[0.01, 10]`, not `[1.5M, 2M]` (the
  original range made Laplace smoothing overwhelm the actual word counts).
- Class-balanced sampling splits on the `label` column, not row position (the RNN
  notebooks used `df.iloc[:len(df)//2]` assuming pre-sorted data).
- Data is shuffled after class-balanced sampling, before any train/val split.
- TF-IDF is fit on the training split only, not the full dataset.
- Stratified 5-fold CV and a majority-class baseline are reported for every model.
- The RNN's fabricated accuracy values (hand-typed after the real training history
  was lost) are removed; `src/models/rnn.py` only reports real logged history.
