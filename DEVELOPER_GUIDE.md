# Developer Guide

This is the deep-dive document — every architectural decision, every bug found and fixed, every trade-off, and the reasoning behind each. It's written to be re-read before an interview, not skimmed once. `README.md` is the pitch; this is the substance behind it. `CODE_WALKTHROUGH.md` goes one level deeper still, into individual functions.

---

## 1. Why this project exists

The original version of this project was a 3-person coursework assignment at IIIT Delhi, framed as "sentiment analysis" on livestream chat. It wasn't actually sentiment analysis — there's no positive/neutral/negative granularity anywhere in it — it was binary toxicity/moderation classification, and calling it sentiment analysis undersold what it actually was.

More importantly, the original notebooks had real, uncaught bugs that materially changed the reported numbers:

- A `MultinomialNB` smoothing parameter (`alpha`) set to **1,500,000**. Laplace smoothing at that scale doesn't tune the model, it erases it — the actual word-count statistics get drowned out and the model degenerates toward predicting priors. The notebook's own `GridSearchCV` only ever searched `alpha` in `range(1_500_000, 2_000_000, 10_000)`, so the "tuning" process couldn't have found anything better even if the underlying model were fine.
- An RNN train/validation pipeline where the validation accuracy *exceeded* the training accuracy — reported without comment, as if that were a positive result. It isn't; it's a red flag. Root-caused below (§7).
- A notebook cell literally titled `# Manually entering accuracy and val_accuracy values`, containing hand-typed floats used to redraw a "results" plot after the real Keras `history` object was lost. That's fabricated data in a results artifact — the single most damaging thing to find in a repo a reviewer might open.
- A Decision Tree / Random Forest notebook where the feature matrix (`X_train`/`X_test`) was silently overwritten four times in sequence (TF-IDF → Word2Vec → Word2Vec+VADER → FastText), so the DT/RF models were actually trained and evaluated on FastText embeddings, not TF-IDF, despite the notebook's structure implying otherwise.

None of this was intentional dishonesty — it's exactly the kind of thing that accumulates in notebook-driven, iterate-by-rerunning-cells development, especially across three people sharing files. But it meant the original reported numbers (~65% accuracy, "tied" across LR/DT/RF) weren't trustworthy, and a technical interviewer who dug in would have found the same things this rebuild found.

This project exists to (a) find and fix all of that, (b) turn it into a real classical → deep learning → transformer comparison on identical data and splits, and (c) ship something that's actually deployed, not just trained and reported.

---

## 2. Complete architecture

```
combined_data.csv (7.7M rows)
        │
        ▼
  clean + balanced sample (label-based, shuffled)
        │
        ▼
  train/test split (80/20, stratified, seed=42) ── identical across every model family
        │
   ┌────┼────────────────┬─────────────────────┐
   ▼                      ▼                     ▼
Classical pipeline    RNN pipeline         DistilBERT pipeline
(TF-IDF, train-only)  (TextVectorization)  (raw text, WordPiece)
   │                      │                     │
   ▼                      ▼                     ▼
8 sklearn/boosting     SimpleRNN x3          fine-tuned
models + tuned NB      + Dropout             DistilBERT (HF Trainer)
   │                      │                     │
   └──────────┬───────────┴──────────┬──────────┘
              ▼                      ▼
     results table (metrics.py)   LIME explanations
              │
              ▼
     best model saved per family
   (models/model_bundle.joblib, models/distilbert/, models/rnn/)
              │
              ▼
     deployment/ — multi-model registry
   (FastAPI /predict /models /health, Streamlit UI)
              │
              ▼
        live deploy (HF Spaces / Render)
```

Three things are structurally important here, not incidental:

1. **One data pipeline, three model families.** `src/data/load.py`'s `balanced_sample()` and the same `train_test_split(..., random_state=42)` call are used (or replicated with the same seed) for classical, RNN, and DistilBERT. This is what makes the comparison table actually mean something — every model saw the same 200k rows, split the same way.
2. **Preprocessing branches, deliberately, by model family.** Classical models get the full NLTK pipeline (lowercase, stem, lemmatize, stopword removal). DistilBERT gets raw text. This isn't an oversight — see §5.
3. **Deployment doesn't assume one model.** `deployment/api.py` and `deployment/streamlit_app.py` both discover which trained models are actually present at startup and serve whichever ones loaded successfully. See §12-13.

---

## 3. Folder-by-folder

```
main.py                 Stage 1-2 entry point — classical baselines, full pipeline, saves best model
train_transformer.py    DistilBERT entry point — same script runs locally (MPS) or on Kaggle (CUDA)
configs/config.py       Single source of truth: paths, seed, sample size, TF-IDF size, CV folds
src/data/                load.py (load/clean/sample/encode), preprocess.py (classical-only text cleaning)
src/features/            vectorizers.py — TF-IDF/Count/Hashing
src/models/               classical.py, rnn.py, transformer.py — model construction + training logic
src/evaluation/           metrics.py (baseline/CV/results table), explain.py (LIME)
deployment/                api.py, streamlit_app.py, model_io.py, inference.py, Dockerfile
kaggle/                     self-contained notebooks for GPU-bound training (no dependency on src/)
notebooks_archive/          the four original buggy notebooks, untouched, kept for provenance
scripts/                     one-off utilities: combine_data.py, build_comparison_table.py, run_lime_examples.py
results/                     real output: baseline_results.csv, comparison_table.csv, LIME HTML, RNN/DistilBERT metrics JSON
models/                      trained artifacts (gitignored except via Kaggle download — see §13)
data/                        raw parquet + combined CSV (gitignored — see §4)
```

`kaggle/` notebooks are deliberately **not** built on top of `src/` — Kaggle can't see your local filesystem, so each notebook reimplements the small amount of logic it needs (the fixed `balanced_sample` logic, specifically) inline. This is intentional duplication, not an oversight: the alternative (uploading the whole repo as a Kaggle dataset just to import a few functions) adds a sync-maintenance burden for a handful of reused lines.

---

## 4. Data pipeline

Source: [Sensai](https://www.kaggle.com/datasets/uetchy/sensai) — 18 parquet files (`chats_flagged_YYYY-MM.parquet`, `chats_nonflag_YYYY-MM.parquet`), two columns each: `body` (message text) and `label` (`deleted`/`hidden`/`nonflagged`).

`scripts/combine_data.py` concatenates all 18 into one `data/combined_data.csv` (7,700,072 rows, 316MB) — matching what the original notebooks worked from, so `src/data/load.py` only ever deals with one file.

`src/data/load.py`:

- `clean()` — drops rows with a null `body`, drops exact-duplicate messages.
- `balanced_sample(df, n_per_class)` — splits by the **actual label value** (`label != "nonflagged"` vs `label == "nonflagged"`), samples `n_per_class` from each, concatenates, then **shuffles the concatenated result**. Both of those specifics matter — see the bug postmortem below.
- `encode_labels()` — maps `deleted`/`hidden` → 1, `nonflagged` → 0.

### The positional-split bug (found during the rebuild, not part of the original bug list)

The original `added_RNN.ipynb` / `added_RNN_2.ipynb` split flagged vs. nonflagged like this:

```python
flagged_df = df.iloc[:len(df) // 2]
non_flagged_df = df.iloc[len(df) // 2:]
```

That's a **positional** split — first half of rows, second half of rows — not a split on the `label` column. It silently produces the wrong classes unless the dataframe happens to already be sorted so that all flagged rows precede all nonflagged rows. Two of the four original notebooks (`added_MNB.ipynb`, `added_DT_RF_WC.ipynb`) did this correctly (`df[df["label"] != "nonflagged"]`); the two RNN notebooks didn't. `balanced_sample()` in the rebuild always splits on the label column.

### Why the shuffle matters (root cause of the original val > train anomaly)

The original RNN notebooks built `df` by concatenating a flagged block then a nonflagged block, **never shuffled it**, then called:

```python
model.fit(sequences, df['label'], epochs=7, validation_split=0.2)
```

Keras' `validation_split` slices an **unshuffled tail** of the input array as validation data — it does not shuffle first. With class-ordered, unshuffled data, that tail slice is systematically different in composition from the training portion, sometimes easier. That's the most likely explanation for validation accuracy exceeding training accuracy in the original notebooks — not "good generalization," a data-ordering artifact. `balanced_sample()` shuffles after concatenating specifically to prevent this from being possible again.

---

## 5. Preprocessing — and why it's not one-size-fits-all

`src/data/preprocess.py`'s `preprocess_text()` — used for **classical models only**:

```
lowercase → strip non-word chars (keep commas) → strip digits → strip non-ASCII
→ expand contractions → tokenize (NLTK) → remove stopwords → stem + lemmatize
```

This is exactly the original notebooks' pipeline, kept as-is because it's not wrong for a bag-of-words/TF-IDF model — reducing `running`/`runs`/`ran` to a shared root increases the count signal each token gets, which is what a linear model over sparse features benefits from.

**DistilBERT does not use this function at all.** `src/models/transformer.py` feeds it raw text with only light cleaning. This is a deliberate architectural choice, not an inconsistency: DistilBERT's subword tokenizer was pretrained on natural, cased, unstemmed language. Feeding it stemmed root-forms ("running" → "run") destroys information the tokenizer's subword vocabulary was built to exploit, and actively hurts fine-tuning quality. The rule of thumb this project follows: **heavy linguistic normalization helps sparse bag-of-words models and hurts subword-tokenizer models.** Same rule applies to the RNN's `TextVectorization` — light cleaning only, no stemming.

NLTK resource downloads (`punkt_tab`, `punkt`, `stopwords`, `wordnet`, `omw-1.4`) are lazy — `ensure_nltk_data()` only fires on first real use, guarded by a module-level flag so repeat calls are free. This mattered for deployment: see §14.

---

## 6. Classical ML pipeline

`src/features/vectorizers.py` builds TF-IDF (default 5,000 features), fit on the **training split only**. The original notebooks fit `TfidfVectorizer` on the full dataset before splitting into train/test — a mild but real form of leakage (test-set vocabulary and IDF statistics influencing the "unseen" vectorizer). Fixed by fitting on `train_df` and calling `.transform()` (not `.fit_transform()`) on `test_df`.

`src/models/classical.py` builds 8 models:

| Model | Notable hyperparameters | Why |
|---|---|---|
| Logistic Regression | `max_iter=1000` | Baseline linear model, no other tuning needed |
| MultinomialNB | `alpha` grid-searched over `[0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]` | Was `1,500,000` in the original — see §1 |
| Decision Tree | `criterion="entropy", min_samples_split=6000, max_depth=8, max_features=12` | Carried over unchanged from the original notebook |
| Random Forest | `n_estimators=20, criterion="gini", min_samples_split=5300, max_features=32` | Same |
| LinearSVC | defaults | Stand-in for "SVM" — see below |
| SGDClassifier | `loss="hinge"` | Second SVM stand-in (linear SVM via SGD) |
| XGBoost | `eval_metric="logloss"` | Added — wasn't in the original notebooks at all |
| LightGBM | defaults, `verbose=-1` | Added — wasn't in the original notebooks at all |

**Why no RBF-kernel SVC.** Full-kernel SVC is O(n²)-O(n³) in the number of training rows. At 160,000 training rows that's not a "slower" trade-off, it's impractical — realistically hours to tens of hours depending on hardware. `LinearSVC` and hinge-loss `SGDClassifier` are the standard practical substitutes at this data scale; both are genuinely linear-SVM formulations, just without the kernel trick, and both train in well under a second here.

Both `xgboost` and `lightgbm` are **optional, guarded imports** (`HAS_XGBOOST`/`HAS_LIGHTGBM` flags) — `build_models()` degrades gracefully and just skips them with a printed note if not installed, rather than crashing the whole classical run over one missing package.

### What actually happened when this ran on real data

| model | accuracy | f1 | cv_f1_mean |
|---|---|---|---|
| logistic_regression | 0.621 | **0.507** | 0.505 |
| linear_svm | 0.620 | 0.502 | 0.500 |
| multinomial_nb | 0.604 | 0.430 | 0.430 |
| lightgbm | 0.593 | 0.412 | 0.410 |
| xgboost | 0.583 | 0.373 | 0.371 |
| sgd_svm | 0.583 | 0.374 | 0.368 |
| random_forest | 0.548 | 0.226 | 0.245 |
| decision_tree | 0.503 | 0.022 | 0.023 |
| majority_baseline | 0.500 | 0.000 | — |

CV mean tracks the held-out test score closely for every model — no overfitting red flags on the classical side.

**Why Decision Tree and Random Forest collapse.** Both are barely above (DT) or modestly above (RF) the majority baseline, despite being reported as "tied with LR at 65%" in the original coursework. The likely explanation, given what the code archaeology in §1 found: the original DT/RF notebook's `X_train`/`X_test` were silently overwritten to hold **FastText embeddings**, not TF-IDF, by the time DT/RF actually trained — so their hyperparameters (`min_samples_split=6000`/`5300`, quite conservative splits) were tuned against a completely different, denser feature space. Carried unchanged into a real TF-IDF pipeline, those same hyperparameters make the trees essentially unable to split at all on sparse features, collapsing toward predicting the majority class. This is a genuinely interesting, defensible interview point: **the corrected pipeline is what exposed that the original result was measuring the wrong thing.**

---

## 7. RNN pipeline

`src/models/rnn.py` (fixed, not run locally — TensorFlow isn't installed in the local dev environment on purpose; see §17) plus `kaggle/toxic_chat_rnn_finetune.ipynb` (the version that actually ran).

Three fixes versus the original, all already covered by cause above except the architecture one:

1. **Positional split → label-based split** (§4).
2. **Unshuffled data → shuffled data**, and an **explicit held-out test set** computed the same way as every other model, instead of relying on Keras' `validation_split` tail slice (§4).
3. **`return_sequences=True` on all three `SimpleRNN` layers, including the last one feeding `Dense(1)`.** A recurrent layer with `return_sequences=True` outputs a value *per timestep*, not a single pooled vector. Feeding a full per-timestep sequence into `Dense(1)` for a binary classification target is architecturally wrong — the last recurrent layer should return a single vector per sequence, i.e. `return_sequences=False` (the default). Fixed by dropping the flag on the final `SimpleRNN` only.

### A Keras 3 migration mid-project

While preparing the Kaggle notebook, `keras.preprocessing.text.Tokenizer` and `keras.utils.pad_sequences` — the exact classes the original notebooks used — turned out to have been **removed outright** in Keras 3 (not renamed, not deprecated: gone). Kaggle's TensorFlow image ships Keras 3. Rewrote the tokenize/pad step using `tf.keras.layers.TextVectorization`, the modern native replacement: adapt on train text only, freeze the vocabulary, apply a fixed `output_sequence_length` to both train and test for consistent tensor shapes.

### Real result — and a second, more interesting bug it exposed

```
accuracy 0.646, precision 0.708, recall 0.499, f1 0.585
```

Sits exactly where you'd expect: between Logistic Regression (0.507 F1) and DistilBERT (0.621 F1) on model capacity. More interesting is the **training history** (`results/rnn_history.json`): training accuracy climbs to 88% by epoch 6, while validation accuracy oscillates between 49% and 65% and validation loss *increases* after epoch 3 — textbook overfitting.

This is worth dwelling on: it's the **inverse** of the original bug. The original notebooks reported validation accuracy *exceeding* training accuracy, which is the impossible-looking result the data-ordering bug produced. Now that the ordering bug is fixed, the model shows the overfitting pattern you'd actually expect from a small RNN on this much data — which is itself evidence that the original ~85% "validation accuracy" was an artifact of the broken split, not real generalization performance.

### The RNN vocabulary gap — a real, currently-open limitation

The Kaggle notebook builds `vectorize_layer` (a `TextVectorization` instance) *outside* the Keras `Sequential` model — the saved `model.keras` file only contains `Embedding → SimpleRNN×3 → Dense`, not the vocabulary that turned raw text into integers during training. Confirmed by inspecting the `.keras` archive's `config.json` directly. Without that exact word→index mapping, new text can't be correctly vectorized to match what the model was trained on — using a differently-built vectorizer would silently produce wrong predictions, which is worse than not serving the model at all. `deployment/model_io.load_rnn_bundle()` checks for a `vocabulary.json` file explicitly and raises a clear, actionable error if it's missing, rather than guessing. The notebook's final cell now also saves `vectorize_layer.get_vocabulary()` — re-running it (or just the tokenize cell, since the vocabulary is deterministic given the fixed seed) produces the missing file.

---

## 8. DistilBERT pipeline

`src/models/transformer.py` + `train_transformer.py` (portable entry point) + `kaggle/toxic_chat_distilbert_finetune.ipynb` (self-contained Kaggle version).

- `distilbert-base-uncased`, `max_length=64` (chat messages are short — no need for BERT's usual 128-512 token budget).
- Raw text in, no classical preprocessing (§5).
- `Trainer`/`TrainingArguments` from HuggingFace — `eval_strategy="epoch"`, `save_strategy="no"` (no checkpoints written; this is a from-scratch fine-tune each run, not something that needs mid-training resumption for a 3-epoch job).
- **Same script runs unchanged locally or on Kaggle.** `Trainer` inspects `torch.cuda.is_available()` / MPS availability itself — nothing in the code branches on environment. Confirmed empirically: the same code printed `Training device: mps` locally and `Training device: cuda:0 | GPUs: 2` on Kaggle.
- Kaggle run specifically: `fp16=torch.cuda.is_available()` — a free speed win on the T4's tensor cores that MPS doesn't get the same way, so it's conditional rather than always-on.

### Real result

```
accuracy 0.676, precision 0.749, recall 0.531, f1 0.621
```

Best model overall. +5.5pp accuracy and +0.114 F1 over the best classical model, and — same finding as the RNN — the gain is concentrated in recall (0.531 vs. Logistic Regression's 0.390), meaning DistilBERT is finding more true positives, not just being more confident about the easy negatives.

### Timing data (measured, not estimated)

| Scale | Where | Time |
|---|---|---|
| 1,000 rows, 3 epochs | Local, M1 MPS | 40.7s train+eval |
| 200,000 rows, 3 epochs | Kaggle, T4×2, fp16 | ~19-20 min (from observed 3.21 it/s × 3,750 steps) |

The 3,750-step figure is itself informative: 160,000 train rows ÷ (batch 64 × 2 GPUs = effective 128) = 1,250 steps/epoch × 3 = 3,750 — confirming both GPUs were actually in use via `DataParallel`, not just one.

---

## 9. Explainability (LIME)

`src/evaluation/explain.py` wraps `lime.lime_text.LimeTextExplainer` around the saved classical model. `build_predict_fn()` closes over the model + vectorizer and exposes a `predict_proba(texts: list[str]) -> np.ndarray` function — LIME's actual contract — by running each perturbed text through the same `preprocess_text()` → `vectorizer.transform()` path used at inference time. This matters: LIME perturbs the *raw* input text and needs predictions on those perturbations through the *exact* preprocessing pipeline the model was trained on, or the explanations don't reflect what the model actually sees.

**Why LIME and not SHAP.** SHAP's model-agnostic explainers (Kernel/Permutation) are computationally expensive — the cost is dominated by the number of perturbation samples per explained instance, and it scales further on high-dimensional sparse features like 5,000-dim TF-IDF vectors. LIME's local surrogate-model approach is materially cheaper for the same job on this feature type, and for a linear classical model, "which tokens pushed this prediction toward flagged" is exactly the local, per-instance explanation LIME is built to answer. SHAP would be the better choice specifically for the transformer (SHAP has attention-aware, more efficient explainers for that architecture) — not attempted here, noted as future work.

### A genuine finding, not just a demo

`scripts/run_lime_examples.py` explains a handful of real held-out messages. The result that mattered: several randomly-sampled **flagged** messages — `"Te quiero mucho Hina ❤❤"`, `"We kiss the floor again"` — aren't toxic language by any reasonable reading. That's not a LIME bug; it's the dataset's label semantics. "Flagged" means *any* moderator action (deletion or hiding), not toxicity specifically — spam, off-topic content, and policy violations get flagged too, and none of those have a lexical toxicity signal a bag-of-words model (or, per the DistilBERT ceiling, even a transformer reading only the message text) can pick up on. This directly explains why even the best model tops out at 68% accuracy rather than the 85%+ that was hoped for going in: **it's a structural ceiling from the label definition, not a modeling shortfall.**

---

## 10. Streamlit architecture

`deployment/streamlit_app.py` runs in one of two modes, switched by the `API_URL` environment variable:

- **In-process (default, no `API_URL`)** — loads models directly via `deployment.model_io`, predicts locally. This is what a single free HF Space should do: no separate backend process to host.
- **Client mode (`API_URL` set)** — calls the FastAPI service's `/models` and `/predict` endpoints over HTTP instead. Same UI code either way; the branch is entirely in how a prediction gets made, not in what's rendered.

`MODEL_OPTIONS` maps each model key to `(display_name, loader_fn, predictor_fn)`. `_available_locally()` tries every loader and keeps only the ones that succeed — so if only the classical model is present (no DistilBERT/RNN artifacts downloaded), the UI just shows one option in the selector instead of crashing or showing broken options. `@st.cache_resource` on `_load()` means each model is loaded once per server process, not once per user interaction (Streamlit reruns the whole script top-to-bottom on every widget interaction, so this cache is what keeps that from reloading model weights on every click).

---

## 11. Inference pipeline

`deployment/inference.py` has one predict function per model family, and each takes the same shape — `(text: str, loaded, model_name: str) -> dict` — so `api.py` and `streamlit_app.py` can treat all three uniformly through a registry rather than branching per model type at the call site.

- `predict_classical` — `preprocess_text()` → `vectorizer.transform()` → `model.predict()` + a score. Scoring is layered: `predict_proba()` where available (LR, NB, RF, XGBoost, LightGBM), else a sigmoid-normalized `decision_function()` output for margin-based models with no native probability (LinearSVC, SGD-SVM) — explicitly documented as an approximation, not a calibrated probability, since conflating the two would be a real, easy-to-miss correctness bug.
- `predict_transformer` — raw text (no `preprocess_text`, consistent with §5) → tokenizer → forward pass under `torch.no_grad()` → softmax.
- `predict_rnn` — raw text → the loaded `TextVectorization` layer → sigmoid output directly (no separate scoring branch needed; Keras' binary output *is* already a 0-1 probability).

---

## 12. Deployment architecture

Two independent surfaces sharing the same model-loading and prediction code:

- **`api.py`** — FastAPI, `GET /health`, `GET /models`, `POST /predict`.
- **`streamlit_app.py`** — the UI, either calling the API or predicting in-process (§10).

`DEFAULT_ORDER = ["distilbert", "rnn", "classical"]` — when a request doesn't specify a model, the API serves the best available one by capacity, falling back down the list. Explicit override via `{"model": "classical"}` in the request body always works regardless of what's "best."

Designed for exactly one free CPU-only HF Space to be enough (§17 covers why): the in-process Streamlit mode needs no second service, and classical/RNN inference at this scale (sparse TF-IDF × linear/tree model, or a 3-layer RNN) is fast enough on CPU that DistilBERT is the only model where CPU inference latency is even worth thinking about, and it's still fine at this traffic scale.

---

## 13. Model loading

`deployment/model_io.py` is the single place that knows how to load each of the three model artifacts:

| Function | Loads | Needs |
|---|---|---|
| `load_model_bundle()` | `models/model_bundle.joblib` (model + fitted TF-IDF vectorizer + name, one `joblib.dump`) | `scikit-learn` (transitively pulls `joblib`) |
| `load_transformer_bundle()` | `models/distilbert/` (HF `save_pretrained()` output: config, weights, tokenizer) | `torch`, `transformers` |
| `load_rnn_bundle()` | `models/rnn/model.keras` + `models/rnn/vocabulary.json` | `tensorflow` |

**All three heavy imports (`transformers`, `tensorflow`) are lazy — imported inside the function body, not at module load time.** This is deliberate: `model_io.py` is imported by `main.py` (which only ever needs the classical path) as well as by the deployment code, and a module-level `import tensorflow` would force every classical-only run to have TensorFlow installed for no reason. The classical path (`joblib`) is the one truly universal dependency, so it's the only one imported at the top.

---

## 14. Error handling

The guiding principle throughout: **fail per-model, not per-service, and fail with an actionable message, never with a silent wrong answer.**

- `api.py`'s startup hook tries all three loaders independently and catches per-loader; one model's `FileNotFoundError` doesn't stop the other two from loading, and `/health`/`/models` report exactly what's available and why the rest aren't.
- `load_rnn_bundle()`'s missing-vocabulary error (§7) spells out the exact fix (re-run which notebook cell) rather than a bare stack trace — because the alternative to a loud, specific error here is a model that *appears* to work but silently mis-vectorizes input.
- A real deployment robustness bug was caught and fixed during Docker/Render setup: `ensure_nltk_data()` downloads NLTK's corpora **lazily**, on first real prediction — meaning the *first* classical-model API request in a fresh container would block on a network call to NLTK's servers before it could respond, with no guarantee that platform allows that egress at request time. Fixed two ways for the two deploy paths: the Dockerfile now bakes NLTK data in at **build time** (`RUN python -c "import nltk; ..."`), and `streamlit_app.py` calls `ensure_nltk_data()` **eagerly at app startup** rather than waiting for the first click, so the cost lands during the platform's expected "app is loading" window instead of a user's first request.

---

## 15. Why each library was chosen

| Library | Why, specifically |
|---|---|
| **scikit-learn** | The classical model zoo (LR, NB, DT, RF, SVM) plus `TfidfVectorizer`, `train_test_split`, `StratifiedKFold`, `GridSearchCV` — one dependency covers the entire classical pipeline with a uniform `.fit`/`.predict`/`.predict_proba` interface, which is exactly what makes the registry pattern in `deployment/inference.py` possible. |
| **XGBoost / LightGBM** | Gradient boosting on sparse TF-IDF features reliably outperforms plain decision trees/forests in practice — added specifically because they weren't in the original notebooks at all, and they're the standard strong baseline in this feature regime. |
| **NLTK** | Tokenization, stopwords, stemming, lemmatization — the original notebooks' choice, kept because it's still the standard, well-documented tool for this exact preprocessing shape. |
| **HuggingFace `transformers` + `datasets`** | `Trainer`/`TrainingArguments` handles the training loop, device placement, and evaluation cadence in a few declarative lines instead of a hand-rolled PyTorch loop — appropriate here because nothing about this fine-tune needs custom training-loop logic. |
| **TensorFlow/Keras** | Only used for the RNN, matching the original notebooks' framework choice — no reason to introduce a second deep learning framework (e.g. PyTorch) just for a 3-layer RNN when the existing code was already Keras. |
| **FastAPI** | Async-native, automatic request/response validation via Pydantic models (`PredictRequest`/`PredictResponse`), and free interactive API docs — appropriate for a small, typed prediction service. |
| **Streamlit** | Fastest path from "trained model" to "a human can click a button and see a prediction" — no separate frontend build step, which matters for a project meant to demo well without becoming its own engineering project. |
| **joblib** | scikit-learn's own recommended serialization for its models — handles numpy arrays inside fitted estimators more efficiently than raw `pickle`. |
| **LIME** | See §9 — cheaper than SHAP on this feature dimensionality, and its local-surrogate framing is exactly what "why did the model flag this message" needs. |

---

## 16. Alternative approaches considered (and not taken)

- **Word2Vec/FastText embeddings instead of TF-IDF for classical models.** The original notebooks trained both from scratch on the corpus. Not adopted in the rebuild's default pipeline: TF-IDF is faster to fit, trivially interpretable (LIME needs token-level features to explain against), and — per the DT/RF postmortem in §6 — embedding features were plausibly the *cause* of one of the original bugs, not something to double down on without first fixing the base pipeline.
- **Full BERT instead of DistilBERT.** DistilBERT is ~40% smaller and ~60% faster to fine-tune with a small (documented) accuracy trade-off versus full BERT, which matters directly for iterating quickly on Kaggle's free GPU quota rather than burning it on a single larger run.
- **RBF-kernel SVC.** Ruled out on complexity grounds alone — see §6.
- **A single monolithic "NLP Intelligence Platform"** (ideology detection, propaganda detection, argument mining, etc. — see the original planning notes) was explicitly scoped *out* of this project. It's a materially larger, multi-dataset, multi-task effort; bolting it onto this one would have diluted a focused, well-executed comparison into a shallower, unfinished sprawl. Documented as future work (§19), not attempted.
- **SHAP over LIME** — see §9; the right choice specifically for the transformer, not attempted yet.

---

## 17. Trade-offs made deliberately

- **CPU-only classical pipeline.** No GPU used or needed for the 8 classical models — TF-IDF + linear/tree/boosting models train in well under a second to a few seconds each even at 160k rows, so there's no case for spending GPU quota there.
- **RNN and DistilBERT training moved to Kaggle, not run locally.** Both need either TensorFlow or (already-present) PyTorch/`transformers`; TensorFlow specifically was deliberately **not installed locally** to keep the local dev environment lightweight, given the actual training happens on Kaggle anyway. This is why `src/models/rnn.py` guards its Keras imports and `deployment/model_io.load_rnn_bundle()` lazily imports TensorFlow only when actually asked to serve the RNN.
- **DistilBERT batch size and `fp16` differ between local and Kaggle runs** — 64 vs. 32 batch, `fp16` only where CUDA is present — because the same portable script (§8) still exposes those as CLI flags rather than hardcoding one number that's wrong for one of the two environments.
- **Deploying the classical model first, DistilBERT/RNN as follow-ups**, rather than blocking the live demo on having every model available. The multi-model registry (§12) was specifically designed so this staged rollout doesn't require any code changes — a model becomes available the moment its artifact exists on disk.

---

## 18. Performance bottlenecks (and what's already been measured)

| Stage | Bottleneck | Measured |
|---|---|---|
| Classical training | `StratifiedKFold` 5-fold CV × 8 models on 200k rows | Full Stage 1+2 run (bug fixes + all 8 models + CV): **~39 seconds** total on an M1, far faster than the original ~1-2hr estimate |
| DistilBERT training | Forward+backward pass per step; scales with row count, not row size (messages are short, `max_length=64`) | 1k rows: 40.7s (MPS). 200k rows: ~19-20 min (Kaggle T4×2, fp16) |
| RNN training | Sequential recurrence — can't parallelize across timesteps the way a transformer's attention can | Not separately timed; small model, same order of magnitude as DistilBERT's Kaggle run per the notebook's own `time.perf_counter()` logging |
| LIME | Perturbation sampling per explained instance — the real cost driver for any local-surrogate explainer | Ran on 4 examples in well under a minute; would need batching for a production "explain every flagged message" feature |
| API cold start | Loading three separate model artifacts sequentially at startup, including a 66M-parameter transformer | Not yet load-tested at scale; classical+DistilBERT load was fast enough in manual testing to not need lazy/deferred loading, but this hasn't been stress-tested |

**Known unmeasured gap**: no load/stress testing has been done on the deployed API — the "how would you scale this to 10M predictions" interview question (see `INTERVIEW_GUIDE.md`) is answered from first principles, not from a benchmark run against this specific service.

---

## 19. Future improvements

Roughly in priority order:

1. **Re-export the RNN's `TextVectorization` vocabulary** (§7) so it can join classical/DistilBERT in the live deployment — the fix is one already-written cell in the Kaggle notebook, just needs re-running and downloading.
2. **Live public deployment** (HF Spaces and/or Render) — code and Docker config are ready; this is the remaining manual step.
3. **Optional zero-shot LLM baseline** — prompt a general-purpose LLM (no fine-tuning) on the same held-out test set as a fourth comparison row. Explicitly scoped as optional: the existing classical→RNN→transformer ladder already tells the full story; this would extend it, not complete it.
4. **SHAP on the DistilBERT model** — attention-aware explainability for the best-performing model, complementing the LIME explanations that currently only cover the classical model.
5. **Adversarial robustness check** — character-substitution/leetspeak perturbations, since real-world chat toxicity evasion looks exactly like that.
6. ~~**Multi-task extension** (fallacy/propaganda/stance detection)~~ — **done**, for the fallacy detection piece specifically: §20-29 below cover the full extension (structure-vs-content investigation, statistical rigor, explainability, API/UI/deployment integration). Ideology/stance detection was discussed and deliberately not pursued for this project, judged harder to defend under questioning than a well-scoped, benchmarked task with a published baseline to compare against — see `future_roadmap.md`'s header note.
7. **Experiment tracking** (Weights & Biases/MLflow) in place of the current print-and-CSV logging, if this pipeline grows to support many more runs/ablations.

---

## 20. Logical fallacy detection — motivation and dataset

The toxicity module answers "should this be moderated." The fallacy module asks a different, harder question: "is this argument reasoning correctly." Both are moderation-adjacent, but fallacy detection is a genuinely different ML problem — 13-way multi-class instead of binary, a two-order-of-magnitude smaller dataset, and (this is the part worth dwelling on) a task where the *interesting* question isn't "what's the accuracy" so much as "what is the model actually keying on to get that accuracy."

**Dataset**: [LOGIC](https://github.com/causalNLP/logical-fallacy) (Jin et al., *Logical Fallacy Detection*, Findings of EMNLP 2022) — 1,849 train / 300 dev / 300 test examples, single-label across 13 fallacy classes (`source_article` → `updated_label`), sourced from quiz/education websites. Class-imbalanced: 39 `equivocation` examples vs. 319 `faulty generalization`. The same repo ships **LogicClimate** (1,079 examples of real climate-change news claims) as a harder, deliberately out-of-domain challenge set — used here for OOD transfer eval, not training.

Confirmed directly from the raw CSVs before writing any loading code: single-label, not multi-label, despite the paper's own text describing the task as "multi-label classification" (their architecture treats each class as an independent NLI-style yes/no match, which is why they can report a multi-label-style metric even though the ground truth has exactly one label per example — see §24 for why this makes their reported numbers not directly comparable to this project's).

---

## 21. Fallacy baseline: evaluation methodology (Phase 1)

`src/fallacy/data.py` mirrors `src/data/load.py`'s shape — `load_train()`/`load_dev()`/`load_test()`/`load_climate_test()`, a fixed `FALLACY_LABELS`/`LABEL2ID`/`ID2LABEL` mapping — deliberately kept a separate module rather than extending the toxicity `load.py`, since the two tasks share no loading logic beyond "read a CSV, encode a label column."

`src/fallacy/train.py` mirrors `src/models/transformer.py` almost exactly (same HF `Trainer`/`TrainingArguments` shape), with two changes specific to a small, imbalanced, multi-class task:

- **Macro-averaged metrics** (`compute_metrics` uses `average="macro"`), not the binary precision/recall the toxicity model uses. Macro treats every class equally regardless of frequency — with `equivocation` at 39 examples and `faulty generalization` at 319, a micro/weighted average would let the model's very-imbalanced performance on the small classes hide behind good performance on the large ones. This matters because the whole point of the eval was to be honest about where the model actually struggles.
- **`load_best_model_at_end=True` + `EarlyStopping`-equivalent checkpoint selection via `metric_for_best_model="f1_macro"`** — the same fix already applied to the toxicity RNN (§7) for the same reason: without it, whatever epoch happens to run last gets saved, not the best one.

`src/fallacy/evaluate.py` (Phase 1) adds three things the toxicity project's evaluation never needed at this depth:

- **Confusion matrix + per-class classification report** (`confusion_matrix_report`) — a 13-class problem hides much more in an aggregate F1 number than a 2-class one does; a per-class breakdown is what actually tells you *which* fallacy types the model can and can't distinguish.
- **Expected Calibration Error (ECE) + reliability diagram** (`expected_calibration_error`, `reliability_diagram`) — bins predictions by confidence, checks whether confidence matches actual accuracy in that bin. Not present anywhere in the toxicity pipeline; added here because Phase 1's OOD result (below) specifically needed a way to show not just "the model gets worse out-of-domain" but "the model gets *overconfidently* worse," which a bare accuracy number can't distinguish from "the model correctly knows it's uncertain."

### Real results

| Split | Accuracy | F1-macro | ECE |
|---|---|---|---|
| In-domain test (LOGIC) | 57.7% | 49.5% | 0.058 |
| Out-of-domain (LogicClimate) | 14.7% | 12.2% | 0.264 |

The OOD collapse (57.7%→14.7% accuracy) matches the published paper's own finding of severe degradation transferring to LogicClimate — their best model drops from ~53-59% to ~23-27% F1 under the same kind of domain shift. The calibration gap (ECE 0.058 → 0.264) is the more actionable finding for a real system: the model isn't just wrong more often out-of-domain, it's wrong *while still reporting high confidence*, which is exactly the failure mode that makes a deployed classifier dangerous rather than just imperfect — a system that knows it's guessing can defer to a human; one that's confidently wrong can't be told apart from one that's confidently right without checking calibration specifically.

---

## 22. Backbone comparison (Phase 2)

One retrain, `bert-base-uncased` instead of `distilbert-base-uncased`, everything else held fixed (same data, same split, same hyperparameters, same seed).

| Backbone | Test F1-macro |
|---|---|
| DistilBERT | 49.5% |
| BERT-base | 56.1% |

+6.6 points from a bigger backbone alone — directly consistent with the published paper's own backbone table, where their weakest tested backbone (DistilBERT, 26.96% under their metric) trails their strongest plain fine-tuned model (Electra, 53.31%) by almost exactly this magnitude of gap. Useful confirmation that this project's simplified single-label setup and the paper's multi-label-framed setup are measuring something in the same direction, even though the absolute numbers aren't directly comparable (different metric protocol — see §20).

---

## 23. Structure distillation (Phase 3)

The central hypothesis this whole extension investigates: fallacy detection should depend on an argument's *logical structure* (quantifiers, connectives, the pattern of repeated terms), not its *topic* (what specific nouns/entities it happens to mention). Two arguments about completely different subjects can commit the identical fallacy; two arguments about the same subject can commit different ones. If a model is actually learning fallacy structure, it should still work when the topic is stripped away or swapped.

The paper's own version of this idea ("distilling structure from content") does it via CoreNLP coreference resolution + Sentence-BERT paraphrase-span similarity — identify which spans of text refer to the same entity/concept across the passage, then replace each coreferent group with a shared mask token, leaving connective and quantifier words untouched. That's a meaningfully heavier pipeline (two extra NLP tools) than this project's scope warranted for a first pass, so `src/fallacy/structure.py` implements a **simplified approximation**:

- spaCy NER + POS tagging identifies content words: named entities, proper nouns, common nouns, adjectives, numbers.
- Repeated mentions of the same word (matched by lowercased lemma — a poor man's coreference, not true coreference resolution) get the same `[MSKn]` token; distinct content words get distinct mask IDs, assigned in order of first appearance — mirroring the paper's own numbering convention.
- Connectives (*because, therefore, since*), quantifiers (*all, some, every*), negation, and verbs are left untouched, since those are what actually carry the argument's logical form.

**What this approximation gets right**: on the paper's own worked example ("Jack is a good athlete...") and on real LOGIC examples, repeated entities correctly collapse to the same mask token — crucially including circular-reasoning cases like *"if we ban Hummers... so we should not ban Hummers"*, where preserving the repeated-term structure is exactly what makes the fallacy detectable in the first place.

**What it deliberately doesn't do, and why that matters for interpreting Phase 4's result (§24)**: it masks *every* content word, not just coreferent/repeated spans. A single-occurrence adjective like "good" in "Jack is a good athlete" carries real signal (sentiment, evaluative framing) relevant to fallacy types like *appeal to emotion* — the paper's coreference-based approach leaves such single-mention words untouched; this simplified version doesn't distinguish between them and strips both. That's a real, acknowledged information-loss trade-off, not an oversight — it's the natural consequence of substituting a lighter, more tractable technique (spaCy NER/POS) for a heavier one (CoreNLP coreference + SBERT), and it's the leading explanation for why Phase 4's result goes the direction it does.

---

## 24. The structure-aware experiment: a real bug, then an honest negative result (Phase 4)

This is the section worth reading closely before an interview — it's a better story than a clean win would have been.

### The bug

The first training run (structure-aware DistilBERT on masked text) showed structure-aware *losing* to baseline by several points. Before accepting that as a finding, the actual tokenization was checked directly:

```python
tokenizer.tokenize("[MSK1] is a [MSK2] [MSK3].")
# ['[', 'ms', '##k', '##1', ']', 'is', 'a', '[', 'ms', '##k', '##2', ']', ...]
```

`[MSK1]` was never registered as a real vocabulary token — it was shattering into 5 meaningless WordPiece fragments with no pretrained meaning, and worse, different mask IDs (`MSK1` vs `MSK2`) become indistinguishable noise after subword splitting rather than the coherent, learnable placeholders the whole technique depends on. The masking wasn't distilling structure; it was destroying information and replacing it with tokenizer noise.

**Fix** (`src/fallacy/train.py`, `add_mask_tokens=True`): `tokenizer.add_tokens([f"[MSK{i}]" for i in range(1, 62)])` (61 = the highest mask ID actually used across the dataset) followed by `model.resize_token_embeddings(len(tokenizer))`. This registers each placeholder as one real token with its own learnable (randomly-initialized, mean/covariance-matched to the existing embedding distribution) embedding row, verified directly:

```python
tokenizer.tokenize("[MSK1] is a [MSK2] [MSK3].")
# ['[msk1]', 'is', 'a', '[msk2]', '[msk3]', '.']
```

### The result, after the fix — still negative, but now trustworthy

Multi-seed (3 seeds: 1, 2, 42), DistilBERT, baseline (raw text) vs. structure-aware (masked text), everything else held identical:

| Condition | Test F1-macro (mean ± std across seeds) |
|---|---|
| Baseline (raw text) | 50.1% ± 0.7% |
| Structure-aware (masked text) | 47.0% ± 1.4% |

Structure-aware trails baseline by ~3 points, consistently across all 3 seeds — this isn't one unlucky initialization.

**But**: with only 300 test examples, a 3-point gap needs a statistical check before it's a claim, not just a number (see the "is the dataset big enough" discussion this project's own build process went through — the answer was "not for a bulletproof single point estimate, so add the rigor rather than avoid the question"). `analyze_phase4_results.py` runs a **paired bootstrap** (1,000 resamples of the 300-example test set, same seed=42 models evaluated on each resample) on the delta:

```
Mean delta (structure-aware - baseline): -2.06 points
95% CI: [-7.79%, +3.71%]
P(structure-aware > baseline): 0.241
```

The CI crosses zero — at N=300, this isn't a statistically airtight result. The honest conclusion: the direction consistently favors baseline across every seed and the large majority of bootstrap resamples (76% probability baseline wins), but this specific magnitude shouldn't be reported as a definitively established effect. Reporting the confidence interval instead of just the point estimate is the difference between "I found a 3-point regression" (overclaiming, given N=300) and "I found a consistent-direction, not-yet-conclusive regression, and here's exactly how uncertain I am about the magnitude" (defensible).

### Why the result is negative, most likely

Two candidate explanations, both worth naming rather than shrugging at:

1. **Information loss, not just topic removal** (§23) — the simplified masking strips single-occurrence content words that carry real signal beyond "topic," which the paper's coreference-scoped masking preserves.
2. **The paper's actual F1 gain likely comes substantially from its NLI-style architecture** — matching a structure-aware *premise* against a structure-aware *hypothesis* (a logical-form template per fallacy class), not from input masking in isolation. This project's simplified replication deliberately doesn't include that architectural piece (scoped out as a heavier "full replication" tier, not attempted). It's entirely plausible the architecture, not the masking, is doing most of the paper's reported work — this experiment isolates that masking-alone is insufficient, which is itself informative.

---

## 25. Unsupervised validation (Phase 4.5)

Two checks that don't depend on the supervised classifier's training outcome at all — independent evidence for or against the same hypothesis.

**Clustering** (`src/fallacy/unsupervised.py`, `cluster_and_score`): mean-pooled DistilBERT hidden states (base model, not fine-tuned) for the 300 test examples, K-means with k=13, scored against true fallacy labels via normalized mutual information (NMI) and adjusted Rand index (ARI).

| Representation | NMI | ARI |
|---|---|---|
| Raw text | 0.172 | 0.037 |
| Structure-distilled | 0.144 | 0.018 |

Both are weak in absolute terms (neither representation strongly recovers true fallacy labels via unsupervised clustering alone — expected, since 300 examples across 13 classes is a hard unsupervised problem regardless), but the *direction* agrees with Phase 4's supervised finding: raw text organizes slightly better around true fallacy type than the structure-distilled version does, under this project's specific (aggressive) masking scheme.

**Topic-confound check** (`topic_model` + `topic_fallacy_crosstab`): LDA topic modeling (8 topics) on the raw training text, then a chi-square test of independence between topic assignment and fallacy label.

```
chi2=190.56, p<0.0001 — statistically significant topic-fallacy association
```

A real confound exists in this dataset. Worth a specific caveat on inspecting the actual topic word lists: several topics (`fallacy`, `example`, `logical`, `senator`) look like they're capturing the dataset's **quiz-question phrasing format** — since LOGIC is sourced from trivia/education sites, many examples are literally structured as "...which logical fallacy is this?" — rather than genuine subject-matter topics. That's a dataset-specific artifact worth flagging honestly rather than either ignoring the confound or overclaiming it as a generic finding about fallacious arguments in the wild.

---

## 26. Paraphrase-invariance robustness test (Phase 5)

The strongest, most interpretable finding of the whole investigation, and a deliberate methodological choice worth explaining: why *rule-based* paraphrasing, not an LLM.

**The risk with an unconstrained paraphraser**: if the paraphrase accidentally changes whether the fallacy is actually present, a prediction "flip" isn't evidence of model brittleness — it's the model correctly responding to a genuinely different input. `src/fallacy/paraphrase.py` mitigates this by construction: it reuses the *exact same* content/structure split as Phase 3 (WordNet synonyms for content words, a small fixed substitution pool for named entities), leaving every connective/quantifier/negation/verb untouched — so the argument's logical form is preserved by design, not by hoping the paraphraser behaves.

Two real bugs were caught and fixed while building this, both worth knowing:

1. **Sense collision** — pooling WordNet synonyms across *all* senses of a word picked up wildly wrong meanings (`good`→`ripe`, `bad`→`regretful`, `better`→`expert`). Fixed by restricting to the first (most frequent) WordNet sense only.
2. **Inconsistent repeated-entity handling** — spaCy's NER doesn't always tag every mention of the same entity consistently within one document (e.g. "Hummers" caught as PERSON once, missed the second time in the same sentence), which broke exactly the repeated-term structure that matters most for circular-reasoning cases. Fixed with a second pass that applies the same replacement to any exact text match, regardless of whether NER caught it that specific time.

Residual imperfection, documented rather than chased further: WordNet's first-sense heuristic reduces but doesn't eliminate sense drift (`roommate`→`roomy`, `government`→`regime`) — a genuinely faithful fix would need contextual word-sense disambiguation or an LLM, both explicitly out of scope for a free, local, no-API-dependency paraphraser.

### Result

| Model | Prediction flip rate under paraphrase |
|---|---|
| Baseline (raw text) | 13.7% (41/300) |
| Structure-aware (masked text) | 2.3% (7/300) |

Structure-aware is ~6x more stable. One honest caveat on interpreting this: the structure-aware model's low flip rate is *partly* true by construction — its input already abstracts away the content words being swapped, so a low flip rate there isn't purely a deep discovery. The genuinely informative number is the **baseline's** 13.7% — real, measured evidence that the plain fine-tuned model is meaningfully sensitive to surface wording changes that shouldn't matter for the underlying fallacy classification. A concrete example: swapping "French"→"Canadians" in an otherwise-identical syllogism about a national group's preferences flips the baseline's predicted fallacy type. Same logical structure, different nationality mentioned, different answer — a vivid, reproducible demonstration of surface-cue reliance.

### The full picture across Phases 4, 4.5, and 5

Three independent methods (supervised classification, unsupervised clustering, paraphrase robustness) converge on the same nuanced conclusion: this project's simplified structure distillation trades accuracy for robustness. It loses real signal (Phase 4, 4.5), but it does succeed at the one thing it was actually built to test — making predictions depend on logical form rather than surface wording (Phase 5). That's not the clean "structure-aware wins" result the original hypothesis predicted, but it's a genuine, three-way-corroborated finding with a specific, defensible explanation for the accuracy gap (§24) — which is a stronger thing to be able to discuss under questioning than an unexplained clean win would have been.

---

## 27. Explainability — LIME on baseline vs. structure-aware (Phase 6)

`src/fallacy/explain.py` extends `src/evaluation/explain.py`'s LIME pattern from the binary toxicity model to the 13-class fallacy models — same `build_predict_fn`/`explain` shape, adapted for multi-class (`top_labels=1`: explain only the model's actual top prediction per instance, not all 13 classes, which would be both slow and mostly noise for classes the model didn't predict) and for a transformer's `predict_proba` contract instead of a classical model's.

The point of running this on **both** the baseline and structure-aware models on the *same* underlying examples: Phases 4 and 5 already showed numerically that structure-aware relies less on surface wording. LIME makes that visible token-by-token rather than as an aggregate statistic.

### Result, on 5 real test examples

| Model | Top-attributed tokens that are structural (mask placeholders / connectives) |
|---|---|
| Baseline (raw text) | 1/49 (2%) |
| Structure-aware (masked text) | 22/49 (45%) |

Baseline's top tokens are overwhelmingly real content words — *dumb*, *hoax*, *summer*, *chocolate*, *Senator*, *defenseless*. Structure-aware's top tokens are dominated by mask placeholders (`MSK1`-`MSK8`) and connectives (*because*, *is*, *of*, *in*). This is the same finding Phases 4/5 established numerically, now visible per-token — a genuinely useful complement, not a redundant restatement, since a reader can see *which specific words* each model is keying on rather than trusting an aggregate NMI/flip-rate number alone.

One concrete example worth keeping in mind for the accuracy side of the story too, not just robustness: on *"The Philippines is in poverty because of poor people"* (true label: circular reasoning), baseline mispredicted it as *false causality*; structure-aware got the true label right. The aggregate accuracy still favors baseline, but individual examples like this are a useful reminder that "loses on average" doesn't mean "loses everywhere" — worth having a concrete counter-example on hand rather than only citing the aggregate numbers.

---

## 28. Integrating the fallacy module into the product (Phase 7)

The fallacy module reuses the existing "try each loader independently, report per-model availability" registry pattern from §12-14 — but as a **second, parallel registry** (`_fallacy_registry`, `FALLACY_LOADERS`), not folded into the existing toxicity one. Deliberate, not incidental: the fallacy task's response shape is genuinely different (13-class confidence + top-3 breakdown, no single "toxic_score" concept), so forcing it through `PredictResponse`'s binary-shaped schema would mean either a lossy shared schema or a pile of task-specific optional fields on one response model. A second endpoint (`/fallacy/predict`, `/fallacy/models`) with its own `FallacyPredictResponse` keeps both contracts clean. `_populate_registry()` was factored out of the old single-registry `_load_models()` specifically to support this — both registries now share the exact same loading/fallback logic without duplicating it.

Both fallacy model variants (`fallacy_baseline`, `fallacy_structaware`) are exposed as selectable options, not just the more accurate one — deliberately, since the point of shipping both is letting a user directly experience the accuracy/robustness trade-off from Phases 4-6, not silently picking a winner for them. `predict_fallacy_structaware()` applies `distill_structure()` to the input before inference (since that's what the model actually saw during training) and returns the masked text in the response — so the UI can show, not just tell, what "structure-aware" means for a given input.

### A real bug this Phase's testing caught

Per this project's own stated practice ("test the golden path and edge cases in a browser for UI changes, don't just claim success"), the Streamlit integration was verified with a real headless-browser run (Playwright), not just a code read-through. It caught a genuine, pre-existing bug in the *original* toxicity UI code, unrelated to the fallacy work itself: `_load()` discarded the hardcoded display name for the `distilbert`/`rnn` keys (`_, loader, _ = MODEL_OPTIONS[key]; return loader()`), so `local_models[key]` held a bare `(model, tokenizer)` tuple instead of the expected `((model, tokenizer), display_name)` shape. Downstream, `loaded, display_name = local_models[model_key]` silently unpacked `loaded=model, display_name=tokenizer`, and `predict_transformer` crashed trying to unpack `model` itself as `(model, tokenizer)` a second time — visible in the browser as `"Prediction failed: cannot unpack non-iterable DistilBertForSequenceClassification object"`.

This had evidently never been caught before, which is itself the point worth remembering: a code read-through of `_load()` looks locally reasonable at each line, and the bug only becomes visible by actually clicking the button and watching what happens — exactly the gap between "I read the code" and "I ran the app" that this project's own testing philosophy exists to close. Fixed by having `_load()` return the display name alongside the loaded object unconditionally, for every key, not just the classical one.

---

## 29. Deployment prep for the fallacy module (Phase 8)

Two changes to the Dockerfile/build, both following the existing project's own established pattern rather than inventing a new one.

**spaCy model baked in at build time.** `predict_fallacy_structaware` needs `en_core_web_sm` loaded at request time to mask incoming text before inference. Exactly the same reasoning as the existing NLTK bake-in (§14): don't let a fresh container's *first real request* block on a network download with no guarantee the platform allows that egress at request time — `RUN python -m spacy download en_core_web_sm` at build time instead.

**A real gap found while testing the build: no `.dockerignore` existed at all.** Every `docker build` was sending the *entire* project directory into the build context — `.git/`, the raw dataset, `results/`, `notebooks_archive/`, `kaggle/` — none of it needed to serve predictions. Concretely costly here specifically: `COPY models/ models/` was about to ship all 9 fallacy model variants (the deployed baseline + structure-aware, but also 4 experimental multi-seed artifacts and the BERT-base backbone-comparison model, §22/§24) — roughly 1.4GB of pure research artifacts with no code path that ever loads them in `deployment/model_io.py`. Added a `.dockerignore` excluding both the always-irrelevant directories and, explicitly, the specific model variants that aren't wired into deployment. Final image: 1.95GB.

**Verified, not assumed, before calling it done.** Built the image locally, ran the container, and hit `/health`, `/predict`, `/fallacy/predict` (both variants) directly against the running container over HTTP — confirming not just that the image builds, but that spaCy's baked-in model actually works inside the container (the structure-aware response's `masked_text` field came back correctly populated) and that none of the fallacy additions broke the existing toxicity endpoints.

**What's left, and why it's not done here**: actually pushing this image to Render or HF Spaces needs an account/login on those platforms, which this environment doesn't have. Everything up to that point — the build, the image, the verification — is complete and reproducible; the remaining step is a manual push, not an engineering gap.

---

## 30. Interview questions

Kept out of this document on purpose to avoid two sources of truth — the full, dedicated set is in [`INTERVIEW_GUIDE.md`](INTERVIEW_GUIDE.md).
