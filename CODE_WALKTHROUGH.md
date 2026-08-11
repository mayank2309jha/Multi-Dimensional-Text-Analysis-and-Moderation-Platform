# Code Walkthrough

File-by-file: what's in it, why every function/class exists, what algorithm or library choice was made and why, what alternatives were rejected, and what bugs each file specifically prevents (most of them fixes for real bugs found in `notebooks_archive/`). This is the "master study guide" — read a file's real source next to its section here before an interview.

---

## `configs/config.py`

**Purpose**: the single source of truth for every path, seed, and hyperparameter default used across the whole project. No other file hardcodes a path or a magic number that belongs here.

```python
PROJECT_ROOT = Path(__file__).resolve().parent.parent
```

This is the most important line in the file, disproportionate to its length. It derives the project's root directory from *this file's own location on disk* at runtime, rather than a hardcoded absolute path. That's what makes every other path in the project (`DATA_DIR`, `RESULTS_DIR`, `RAW_DATA_PATH`, and — critically — `deployment/model_io.py`'s model paths) portable across machines: it resolves correctly whether the repo lives at `/Users/you/Desktop/...` locally or `/app/...` inside a Docker container, with zero code changes.

`RANDOM_SEED = 42` is used everywhere a split or a sample is taken — classical, RNN, DistilBERT — deliberately the same value in every place, because that's what makes the final comparison table an apples-to-apples comparison (§4 of `DEVELOPER_GUIDE.md`).

`POSITIVE_LABELS = ("deleted", "hidden")` / `NEGATIVE_LABEL = "nonflagged"` centralizes the label mapping so it's defined once, not repeated (and potentially getting out of sync) across `load.py`, the Kaggle notebooks, and anywhere else labels get encoded.

**Bugs this file prevents**: hardcoded absolute paths that break the moment the code runs somewhere other than the original developer's machine; label-mapping typos/inconsistencies across files, since every consumer imports the same two constants instead of redefining `{"deleted": 1, "hidden": 1, "nonflagged": 0}` locally.

**Interview questions**: why is `PROJECT_ROOT` derived from `__file__` instead of hardcoded? (Q71 pattern, portability); why one shared seed everywhere instead of per-experiment randomness? (`DEVELOPER_GUIDE.md` §4).

---

## `src/data/load.py`

**Purpose**: everything about getting from the raw combined CSV to a clean, balanced, correctly-labeled, shuffled dataframe ready for feature extraction — shared by every model family.

- **`load_raw_data(path=None)`** — trivial `pd.read_csv` wrapper, but takes an optional path override rather than always reading `config.RAW_DATA_PATH`, which is what lets `main.py` and `train_transformer.py` both expose a `--data-path` CLI flag for pointing at a different file (e.g. a synthetic smoke-test CSV) without touching the config default.

- **`clean(df, text_col)`** — drops rows with a null `body`, then drops exact-duplicate messages. Order matters slightly: `dropna` first means `drop_duplicates` never has to reason about `NaN` equality semantics.

- **`filter_by_word_count(df, max_words, text_col)`** — reproduces the original notebooks' `<15 words` filter as an available, opt-in utility. Not called by the default pipeline (the rebuild's classical/DistilBERT runs don't apply it), but kept because the original RNN notebooks did use it and it's cheap to preserve as an explicit, callable option rather than deleting a real design choice from the historical pipeline.

- **`balanced_sample(df, n_per_class, ...)`** — the most important function in this file, and the one with the most bug-fixing history behind it. Filters by the **actual label value** (`label != negative_label` vs. `label == negative_label`), not row position — see the docstring's explicit callout of the original `df.iloc[:len(df)//2]` bug it replaces. Samples `n_per_class` from each side with a fixed seed, concatenates, then **shuffles the concatenated result** before returning. The shuffle is not cosmetic: it's the fix for the root cause of the RNN's original impossible val>train accuracy result (Keras' `validation_split` slices an unshuffled tail; unshuffled, class-ordered data makes that tail systematically different from the training portion). Also handles the case where a class has fewer than `n_per_class` available rows, via `min(n_per_class, len(flagged), len(nonflagged))` with a printed warning — so a smaller-than-requested sample degrades gracefully instead of raising.

- **`encode_labels(df, ...)`** — builds `{label: 1 for label in positive_labels}` plus the negative label mapped to `0`, then `.map()`s the label column. Takes `positive_labels`/`negative_label` as parameters (defaulting to the config constants) rather than hardcoding the string literals a second time.

**Why label-based filtering, specifically, over positional**: the whole point of `balanced_sample` existing as a shared, tested function (rather than each notebook reimplementing its own sampling inline, which is exactly how the original bug happened) is that every model family gets the *same*, *correct* logic — fix it once, every consumer benefits.

**Bugs this file prevents**: the positional-split bug (mislabeled classes if the input isn't pre-sorted by label); the unshuffled-validation-split bug; silent mismatches between how different model families sample their training data.

**Interview questions**: Q9-13, Q37, Q40 in `INTERVIEW_GUIDE.md`.

---

## `src/data/preprocess.py`

**Purpose**: the classical-model-only text cleaning pipeline — deliberately *not* used by the DistilBERT or RNN pipelines (see `src/models/transformer.py`'s module docstring, and Q16 in `INTERVIEW_GUIDE.md`).

- **`_NLTK_RESOURCES` / `ensure_nltk_data()`** — a tuple of the five NLTK corpora this pipeline needs (`punkt_tab`, `punkt`, `stopwords`, `wordnet`, `omw-1.4`), downloaded lazily and guarded by a module-level `_nltk_ready` flag so repeat calls after the first are free (no network round-trip, no re-check). This is deliberately simple — earlier in development this used `nltk.data.find()` to check presence before downloading, which turned out to be unreliable against NLTK's zip-packaged resource format and raised a confusing `OSError`; replaced with an unconditional `nltk.download(..., quiet=True)` call per resource, which NLTK itself already no-ops efficiently if the data's present.

- **`get_stopwords()`** — lazily builds and caches the English stopword set as a module-level global, rather than reloading `stopwords.words("english")` (a real disk read) on every single call to `preprocess_text`.

- **`preprocess_text(text) -> str`** — the actual pipeline: null/empty check → lowercase → strip non-word characters except commas (`re.sub(r"[^\w\s,]", "", text)`) → strip digits (`re.sub(r"\d", "", text)`) → strip non-ASCII characters → expand contractions (`contractions.fix`) → NLTK tokenize → remove stopwords → stem *and* lemmatize each remaining token (lemmatize first, since it's dictionary-aware and won't produce a non-word the way stemming alone sometimes does, then stem the lemmatized form for further normalization) → rejoin with spaces. This is the original notebooks' exact pipeline, kept unchanged because nothing about it is wrong *for a bag-of-words model* — see `DEVELOPER_GUIDE.md` §5 for why it would be wrong for a transformer.

- **`preprocess_dataframe(df, text_col)`** — thin wrapper applying `preprocess_text` across a whole column via `.apply()`, calling `ensure_nltk_data()` first so the (possibly slow, first-time) download happens once before the per-row loop starts, not mid-loop on row one.

**Bugs/failure modes this file prevents**: repeated, redundant network calls or disk reads for NLTK data/stopwords on every prediction; feeding stemmed/lemmatized text into a subword-tokenizer model (prevented by *not* being used there at all, which is itself the fix).

**Interview questions**: Q14-19 in `INTERVIEW_GUIDE.md`; also a good prompt for "why remove digits but keep commas" (kept from the original design — commas may correlate with run-on/list-like toxic message patterns; digits carry little toxicity signal and inflate the vocabulary with numeric noise).

---

## `src/features/vectorizers.py`

**Purpose**: three feature-extraction options for the classical models — TF-IDF (the one actually used by default), Count, and Hashing vectorization — each following the same train-only-fit contract.

- **`build_tfidf(train_texts, test_texts, max_features)`** — fits `TfidfVectorizer` on `train_texts` only, then calls `.transform()` (not `.fit_transform()`) on `test_texts`. The inline comment spells out exactly why: the original notebooks fit the vectorizer on the *full* dataset before splitting, leaking test-set vocabulary and IDF statistics into a supposedly-unseen transformation. This is a subtle, easy-to-miss form of data leakage — the model doesn't see test *labels*, but it does see test *vocabulary statistics*, which is still information it shouldn't have during training.

- **`build_count(...)` / `build_hashing(...)`** — the same train/test-fit discipline, offered as alternatives (Count Vectorization, Hashing Vectorization) that were present in the original notebooks but never actually used downstream of their definition. Kept as complete, correct, callable functions rather than deleted, since they were part of the original exploratory work.

**Why `HashingVectorizer` needs no `.fit()` at all**: it uses the hashing trick (a fixed hash function mapping tokens to feature indices) rather than learning a vocabulary — which is why `build_hashing` calls `.transform()` on both train and test directly with no fit step. Worth knowing as a fact distinguishing it from the other two.

**Bugs this file prevents**: the train/test vectorizer-fit leakage described above.

**Interview questions**: Q20, Q23 in `INTERVIEW_GUIDE.md`; "what's the difference between CountVectorizer and HashingVectorizer, and when would you prefer each" (Hashing trades a small risk of hash collisions and losing the ability to invert feature index → original word, for constant memory regardless of vocabulary size — useful at a scale where a learned vocabulary itself becomes a memory problem, not relevant at this project's 200k-row scale but worth knowing).

---

## `src/models/classical.py`

**Purpose**: constructs and trains every classical model in the comparison, plus the tuned `MultinomialNB` search.

- **`tune_multinomial_nb(X_train, y_train, cv)`** — `GridSearchCV` over `alpha in [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]` and `fit_prior in [True, False]`, scored on F1. The docstring explicitly documents what this replaces: the original notebook's `range(1_500_000, 2_000_000, 10_000)` — an alpha range so large that Laplace smoothing overwhelms the actual word-count statistics, making the "tuned" model barely better than predicting class priors regardless of input.

- **`build_models() -> dict`** — returns a name→estimator dict for Logistic Regression, Decision Tree, Random Forest, LinearSVC, SGD (hinge loss), plus XGBoost and LightGBM *if installed* (each gated behind a `try/except ImportError` flag, `HAS_XGBOOST`/`HAS_LIGHTGBM`, checked at module import time). The docstring explains the one deliberate omission: full RBF-kernel SVC, ruled out because it's O(n²)-O(n³) in training rows — impractical, not just slower, at 160,000 rows. `LinearSVC` and hinge-loss `SGDClassifier` are the practical linear-SVM stand-ins used instead. DT/RF hyperparameters (`min_samples_split=6000`/`5300`, `max_depth=8`, etc.) are carried over unchanged from the original notebook — see `DEVELOPER_GUIDE.md` §6 for why that specific choice, applied to the *correct* TF-IDF features this time, produces a collapse rather than the "tied with LR" result originally reported.

- **`train_and_time(model, X_train, y_train, X_test)`** — wraps `.fit()` and `.predict()` with `time.perf_counter()` calls around each, returning both timings alongside the fitted model and predictions. This is what lets the results table report train/predict latency per model, not just accuracy — a real production consideration the original notebooks never captured at all.

**Why gate XGBoost/LightGBM behind optional imports rather than requiring them unconditionally**: `build_models()` (via `classical.py`) is imported by `main.py`, which should still run and produce a useful (if slightly smaller) comparison table on a machine that doesn't have every optional package installed, rather than crashing the entire classical pipeline over one missing package that two other models don't need.

**Bugs/design issues this file prevents**: the broken MNB alpha range; DT/RF hyperparameters silently being tuned against the wrong feature representation (this file doesn't re-tune them — it inherits and documents the issue, per `DEVELOPER_GUIDE.md` §6 and Q30 — but keeping them visible and unchanged, rather than quietly re-tuning without comment, is itself what makes the collapse an honest, explainable finding instead of a hidden one).

**Interview questions**: Q24-36 in `INTERVIEW_GUIDE.md`.

---

## `src/models/rnn.py`

**Purpose**: the fixed SimpleRNN baseline. Not run locally (TensorFlow deliberately isn't installed in the local dev environment — see `DEVELOPER_GUIDE.md` §17) — the version that actually trained lives in `kaggle/toxic_chat_rnn_finetune.ipynb`, reimplementing this same logic self-contained since Kaggle can't import local `src/` code.

- **Guarded Keras import** (`try: from keras... / except ImportError: HAS_KERAS = False`) — same pattern as XGBoost/LightGBM in `classical.py`: importing this module (e.g. transitively, if some other code imports `src.models` broadly) shouldn't crash on a machine without TensorFlow installed; only calling `train()` without Keras available should fail, with a clear, actionable message pointing at the right pip install command for the platform (`tensorflow-macos`/`tensorflow-metal` vs. plain `tensorflow`).

- **`build_sequences(texts, oov_token)`** — Keras `Tokenizer` + `pad_sequences`, matching the original notebooks' tokenization approach exactly (this module intentionally still uses the legacy `keras.preprocessing.text.Tokenizer` API, since it's meant to mirror the original pipeline; the Kaggle notebook that actually trains had to migrate off this API entirely — see the notebook section below).

- **`build_model(vocab_size, max_sequence_length, embedding_dim)`** — `Embedding → SimpleRNN(64, return_sequences=True) → Dropout(0.1) → SimpleRNN(64, return_sequences=True) → Dropout(0.1) → SimpleRNN(64) → Dropout(0.1) → Dense(1, sigmoid)`. The inline comment on the final `SimpleRNN(64)` — `# last recurrent layer: pooled output, not per-token` — marks the fix for a real architecture bug: the original had `return_sequences=True` on *all three* stacked RNN layers, including the last one feeding `Dense(1)`. A recurrent layer with `return_sequences=True` emits one output vector per timestep, not one per sequence; feeding that directly into a single-unit `Dense` layer for binary classification is structurally wrong for this task. Dropping the flag on only the final layer restores the standard "pooled representation → classifier head" shape.

- **`train(df, text_col, label_col, epochs)`** — raises immediately with an actionable message if Keras isn't available; otherwise builds sequences, builds the model, and calls `model.fit(sequences, df[label_col], epochs=epochs, validation_split=0.2, shuffle=True)`. The inline comment above this line is a deliberate warning to future readers: `df` must already be the *shuffled* output of `balanced_sample()` before reaching this function — `shuffle=True` on `.fit()` reshuffles *training batches* each epoch, but does **not** fix `validation_split`'s unshuffled-tail-slice behavior on the *input array itself*. Getting this distinction right is exactly what the original bug got wrong.

**What this file explicitly does NOT contain**: any hardcoded/fabricated accuracy numbers. `train()` returns `history.history` — the real Keras training log — as the only source of truth, a direct, structural fix for the original notebook's `# Manually entering accuracy and val_accuracy values` cell.

**Bugs this file prevents**: the return_sequences architecture bug; any possibility of reporting fabricated training curves, since there's no code path here that lets you report anything other than the real logged history.

**Interview questions**: Q41-43, Q48 in `INTERVIEW_GUIDE.md`.

---

## `src/models/transformer.py`

**Purpose**: DistilBERT fine-tuning logic, used identically by `train_transformer.py` locally and reimplemented self-contained in `kaggle/toxic_chat_distilbert_finetune.ipynb`.

- **Module docstring** — states outright that this deliberately does *not* reuse `preprocess_text`, and why (subword tokenizers want natural, cased text; stemmed root-forms actively hurt them). This is the kind of thing worth being able to explain unprompted, not just when asked.

- **`build_tokenized_datasets(train_df, test_df, tokenizer, max_length)`** — converts each dataframe to a HuggingFace `Dataset`, renaming the label column to `labels` (the name `Trainer` expects), then maps the tokenizer over it in batched mode (`truncation=True, max_length=max_length` — no manual padding here; that's deferred to the `DataCollatorWithPadding` at train time, which pads each *batch* to its own longest sequence rather than padding every example in the dataset to one global max length, saving real compute).

- **`compute_metrics(eval_pred)`** — passed to `Trainer` as its evaluation callback; takes raw `(logits, labels)`, `argmax`s the logits to get predicted classes, and computes the same four metrics (accuracy/precision/recall/F1) used everywhere else in the project — so DistilBERT's numbers are directly comparable to the classical/RNN results table without any metric-definition mismatch.

- **`train(train_df, test_df, model_name, max_length, epochs, batch_size, output_dir)`** — loads the tokenizer and a fresh `AutoModelForSequenceClassification` (num_labels=2, so the classification head is randomly initialized — this is why loading the model always logs `MISSING: classifier.weight` etc., which is expected, not an error), builds the tokenized datasets, sets up `TrainingArguments` (`save_strategy="no"` — no checkpoints written, appropriate for a short, from-scratch 3-epoch run, not something needing mid-training resumption), and hands everything to `Trainer`. **No device-selection code anywhere in this function** — `Trainer` inspects CUDA/MPS availability itself, which is exactly what makes the identical script work unmodified locally and on Kaggle (confirmed empirically: same code printed `mps` locally, `cuda:0` on Kaggle — see `DEVELOPER_GUIDE.md` §8).

**Bugs/mistakes this file prevents**: reusing classical-preprocessing on a subword-tokenizer model (prevented structurally, by not doing it); writing environment-specific device-selection branches that would need separate maintenance for local vs. Kaggle.

**Interview questions**: Q49-60 in `INTERVIEW_GUIDE.md`.

---

## `src/evaluation/metrics.py`

**Purpose**: every model in the project — classical, and (via the same metric functions, conceptually) RNN/DistilBERT — gets evaluated the same way, so the comparison table is metric-consistent.

- **`majority_baseline(y_train, y_test)`** — fits `DummyClassifier(strategy="most_frequent")` (note: on dummy `[[0]] * len(...)` input, since `DummyClassifier` with this strategy ignores `X` entirely and just needs *some* array of the right length) and evaluates it the normal way. Every model in the results table gets compared against this — a model that can't beat predicting the majority class every time isn't adding value, and this project's own results table shows exactly that comparison honestly (e.g. Decision Tree at 0.503 accuracy is barely above the 0.500 baseline).

- **`cross_validate(model, X, y, cv)`** — `StratifiedKFold(shuffle=True, random_state=...)` wrapped around `cross_val_score(..., scoring="f1")`. Stratified specifically so each fold preserves the overall class ratio; shuffled specifically so fold membership isn't accidentally correlated with any residual ordering in `X`/`y` (belt-and-suspenders on top of `balanced_sample`'s own shuffle).

- **`_row(...)` / `evaluate(...)`** — build one results-table row per model: accuracy/precision/recall/F1 plus train/predict time plus CV mean/std, as a plain dict (not a class) — deliberately simple, since this data structure's only job is to become one row of a pandas DataFrame.

- **`results_table(rows)`** — `pd.DataFrame(rows)` sorted descending by F1. F1 chosen as the sort key (not accuracy) because it's the more balanced single-number summary when precision/recall diverge — which they do substantially across this project's models (Q32).

- **`save_results(df, filename)`** — writes to `config.RESULTS_DIR / filename`, returning the path so callers can log/print exactly where the output landed.

**Bugs this file prevents**: inconsistent metric computation across models (e.g. one model's F1 computed with different `zero_division` handling than another's — every call here uses `zero_division=0` uniformly); a results table with no baseline row to contextualize whether a "65% accuracy" number is actually good for this specific class balance.

**Interview questions**: Q34-35 in `INTERVIEW_GUIDE.md`; "why StratifiedKFold and not plain KFold" (preserves class ratio per fold — important even on balanced data, since a fold could otherwise land unluckily skewed on a smaller dataset).

---

## `src/evaluation/explain.py`

**Purpose**: LIME explanations for the classical model's individual predictions.

- **`build_predict_fn(model, vectorizer)`** — validates the model actually has `predict_proba` up front (raises `ValueError` immediately with a clear message if not, rather than letting LIME fail confusingly deep inside its own perturbation loop), then returns a closure. That closure is the actual contract LIME needs: given a **list of raw perturbed text strings**, return a probability array. The closure runs each perturbed string through `preprocess_text()` then `vectorizer.transform()` — the *exact* path a real prediction takes — before calling `model.predict_proba()`. This is the single most important design detail in this file: if the closure preprocessed differently than real inference does, LIME would be explaining a different function than the one actually deployed.

- **`explain(text, model, vectorizer, num_features)`** — thin wrapper constructing a `LimeTextExplainer` and calling `.explain_instance()`, returning LIME's `Explanation` object (which the caller — `scripts/run_lime_examples.py` — uses for both `.as_list()` (token/weight pairs) and `.save_to_file()` (HTML visualization)).

**Bugs this file prevents**: explanations that don't actually reflect the deployed model's real preprocessing pipeline (a subtle but real correctness bug for an explainability tool specifically — an explanation that's wrong about *what the model sees* is worse than no explanation).

**Interview questions**: Q61-67 in `INTERVIEW_GUIDE.md`.

---

## `main.py`

**Purpose**: the Stage 1-2 entry point — the one command that runs the entire classical pipeline end to end and produces a real results table plus a saved best model.

`run_baselines(data_path, sample_per_class, tfidf_features, save_model)` is the whole pipeline in one function, in order: load → clean → balanced-sample → encode labels → preprocess text → stratified train/test split → fit TF-IDF (train-only) → grid-search-tune MultinomialNB → train every other classical model via `build_models()` → build and save the results table → **if `save_model` (default `True`), save the single best-performing (highest-F1, excluding the majority baseline) model + its fitted vectorizer to `models/model_bundle.joblib`.**

That last step is a deliberate design choice worth calling out: `main.py` isn't just a training script, it's also what populates the artifact `deployment/` actually serves. Running `python main.py` end to end is what makes the classical model available to the live API/UI — there's no separate "export for deployment" step.

The `if __name__ == "__main__":` block wires up `argparse` flags (`--data-path`, `--sample-per-class`, `--tfidf-features`, `--no-save-model`) mapping directly onto `run_baselines`'s parameters, all defaulting to the `configs/config.py` values — so the CLI and the importable function share one definition of "default," not two that could drift apart.

**Bugs this file prevents**: a trained model existing only in a notebook's in-memory state with no reproducible path from raw data to a servable artifact — exactly the gap that let the original project's numbers go unverified.

---

## `train_transformer.py`

**Purpose**: the portable DistilBERT entry point — same file, same code, run locally or pasted into the Kaggle notebook.

`run(data_path, sample_per_class, epochs, batch_size, max_length, model_name)` mirrors `main.py`'s shape (load → clean → sample → encode → split) but calls `src.models.transformer.train()` instead of the classical model loop, and wraps the call in `time.perf_counter()` to report total wall-clock time and time-per-epoch — which is exactly the data that produced the "40.7s locally at 1k rows, ~19-20min on Kaggle at 200k rows" comparison in `DEVELOPER_GUIDE.md` §8. Default `sample_per_class=500` (1,000 rows total) deliberately — this file's default is sized for a fast local smoke test, not the full run; the full 100,000/class run is invoked explicitly via `--sample-per-class`.

**Bugs this file prevents**: no way to compare local vs. Kaggle training time without ad-hoc, inconsistent timing code scattered across different environments.

---

## `deployment/model_io.py`

**Purpose**: the one place in the project that knows how to save and load each of the three model artifact formats.

- **`save_model_bundle` / `load_model_bundle`** — `joblib.dump`/`.load` of a dict (`{"model", "vectorizer", "model_name"}`) to/from `models/model_bundle.joblib`. Bundling the vectorizer *with* the model in one file (rather than two separate files) matters: a classical model is meaningless without the exact fitted vectorizer it was trained against — mismatching a model with a different vectorizer's feature space would silently produce garbage predictions, and bundling them together as one atomic artifact makes that mismatch structurally impossible.

- **`load_transformer_bundle(path)`** — checks the directory exists first (clear `FileNotFoundError` with an actionable message otherwise), then **imports `transformers` inside the function body**, not at module level. `AutoTokenizer.from_pretrained` / `AutoModelForSequenceClassification.from_pretrained` both read from the same local directory HuggingFace's `save_pretrained()` wrote to on Kaggle. `model.eval()` is called before returning — putting the model in inference mode (disables dropout, uses running batch-norm statistics if any) as opposed to training mode, which matters for getting deterministic, correct predictions.

- **`load_rnn_bundle(model_path, vocab_path)`** — the most defensively-written loader in the file, because it has two independent ways to fail and both need a clear message: the model file missing, or the **vocabulary file** missing. The vocabulary check has a long, specific error message (not a generic "file not found") because the failure mode it's guarding against is subtle and dangerous: the saved `model.keras` file only contains the RNN's layers (`Embedding → SimpleRNN×3 → Dense`), not the `TextVectorization` layer that turned raw text into integers during training — that object lived outside the saved model in the Kaggle notebook. Without the *exact* word→index mapping used during training, there's no way to correctly vectorize new text; guessing at a substitute vectorizer would silently produce wrong predictions, which is a worse failure than refusing to load at all. If the vocabulary file *is* present, it reconstructs a matching `TextVectorization` layer from the saved vocabulary list and the model's own recorded input shape (`model.input_shape[1]`), so the reconstructed vectorizer is guaranteed consistent with what the model actually expects.

**Why every heavy import (`transformers`, `tensorflow`) is inside its function, not at the top of the file**: this module is imported by `main.py` too (for the classical-only `save_model_bundle`/`load_model_bundle` functions), and a top-level `import tensorflow` would force every classical-only run to have TensorFlow installed for a code path it never touches.

- **`load_fallacy_bundle(path)`** (Phase 7) — the same HF `save_pretrained()`-format loader as `load_transformer_bundle`, kept as a separate function rather than reused directly, so the two model families' loaders can diverge independently (the fallacy models needed a resized embedding matrix for the mask-token vocabulary — `src/fallacy/train.py` — the toxicity DistilBERT never will). `FALLACY_BASELINE_DIR`/`FALLACY_STRUCTAWARE_DIR` point at the two deployed variants.

**Bugs this file prevents**: model/vectorizer mismatches (classical); silently mis-vectorized RNN input from a missing/wrong vocabulary; forcing unnecessary heavy dependencies onto code paths that don't need them.

**Interview questions**: Q45, Q71-72 in `INTERVIEW_GUIDE.md`.

---

## `deployment/inference.py`

**Purpose**: one prediction function per model family, all sharing the same `(text: str, loaded, model_name: str) -> dict` shape — the uniform interface that makes the registry pattern in `api.py`/`streamlit_app.py` possible.

- **`_sklearn_score(model, X)`** — layered scoring: `predict_proba()` where the model has it (LR, NB, RF, XGBoost, LightGBM); otherwise a **sigmoid-normalized `decision_function()`** for margin-based models with no native probability (LinearSVC, SGD). The docstring explicitly flags this second case as an *approximation*, not a calibrated probability — conflating the two silently would be exactly the kind of subtle correctness bug that's easy to ship and hard to notice, since both produce a plausible-looking number in `[0, 1]`.

- **`predict_classical(text, loaded, model_name)`** — `preprocess_text()` → `vectorizer.transform()` → `model.predict()` + `_sklearn_score()`. This is the one prediction path that *does* use `preprocess_text`, consistent with how the classical model was trained.

- **`predict_transformer(text, loaded, model_name)`** — raw text (no `preprocess_text`, per §5/Q16) → tokenizer (`truncation=True, max_length=64`, matching training) → forward pass under `torch.no_grad()` (disables gradient tracking — pure inference, no backprop needed, and this materially reduces memory use) → `softmax` over the two logits.

- **`predict_rnn(text, loaded, model_name)`** — raw text → the loaded `TextVectorization` layer → the model's sigmoid output directly, no separate scoring branch needed since Keras' binary output is already a calibrated-by-training-objective probability in `[0, 1]`.

- **`predict_fallacy_baseline(text, loaded, model_name)`** (Phase 7) — reuses `src/fallacy/evaluate.py`'s `predict()` directly rather than reimplementing inference a third time; returns the predicted label, its confidence, and a top-3 breakdown (not just top-1 — with 13 classes and real confusion between related fallacy types, showing the runner-up predictions is meaningfully more useful than a bare label).
- **`predict_fallacy_structaware(text, loaded, model_name)`** (Phase 7) — applies `distill_structure()` to the input *before* calling `predict_fallacy_baseline`, since that's the only input representation this model variant was ever trained on; returns the masked text alongside the prediction so a caller (the UI, specifically) can show what the model actually saw, not just what the user typed.

**Bugs this file prevents**: presenting an SVM's raw decision-function margin as if it were a calibrated probability without caveat; applying classical-only preprocessing to a transformer input at inference time (the exact inverse of the training-time mistake this project is built around avoiding); evaluating the structure-aware fallacy model on raw text it was never trained to see.

---

## `deployment/api.py`

**Purpose**: FastAPI service exposing `/health`, `/models`, `/predict`; the "multi-model registry with graceful fallback" design in one file.

- **`_load_classical()` / `_load_distilbert()` / `_load_rnn()`** — three tiny wrapper functions, each calling the matching `model_io` loader and returning `(loaded_objects, display_name)` in a consistent shape — normalizing the slightly different return shapes of the three `model_io` functions (the classical loader returns a 3-tuple including its own name; the other two don't carry a name at all) into one uniform interface before they go into the registry.

- **`LOADERS` dict** — maps each registry key (`"classical"`, `"distilbert"`, `"rnn"`) to `(loader_fn, predictor_fn)`. This dict is the actual configuration surface for "what models does this service know how to serve" — adding a fourth model family would mean adding one entry here, not restructuring the endpoint logic.

- **`_load_models()`** (FastAPI `@app.on_event("startup")`) — iterates `LOADERS`, tries each loader independently inside its own `try/except`, and populates `_registry` either as `{"available": True, "loaded": ..., ...}` or `{"available": False, "error": str(e), ...}`. **This is the core of the "one model failing doesn't take the service down" design** — a broken RNN loader (missing vocabulary, Q45) never prevents classical or DistilBERT from loading and serving, because each loader's exception is caught at the per-model level, not the whole-startup level.

- **`GET /models`** — reports `available`/`name`/`error` per registry key, directly exposing the state built above — this is the honesty mechanism: a client (or a human debugging) can always ask exactly what's servable right now and why anything isn't, rather than inferring it from a 503.

- **`GET /health`** — a lighter summary (`status: "ok"` + the list of currently-available model keys) for uptime/liveness checks that don't need the full detail `/models` provides.

- **`POST /predict`** — validates non-empty text first (422 if empty — a client error, not a server error); resolves which model to use — an explicit `req.model` if given, else the first available key walking `DEFAULT_ORDER = ["distilbert", "rnn", "classical"]` (best-available-by-capacity default); 503s with a specific message if the requested/resolved model isn't actually loaded; otherwise calls that model's predictor function and returns its result directly as the response body (FastAPI validates the shape against `PredictResponse` automatically, via Pydantic).

- **`_fallacy_registry` / `FALLACY_LOADERS` / `GET /fallacy/models` / `POST /fallacy/predict`** (Phase 7) — a second, parallel registry, not folded into the toxicity one, because the fallacy task's response shape is genuinely different (13-class confidence + top-3, no single "toxic_score"). `_populate_registry(registry, loaders)` was factored out of the original single-registry `_load_models()` specifically so both registries share the exact same per-model try/except loading logic without duplicating it — the DRY refactor Phase 7 needed, not a rewrite of the pattern itself.

**Bugs/design failures this file prevents**: one model's load failure taking down predictions for the other two; a client unable to tell *why* a model isn't available (missing artifact vs. missing dependency vs. something else) without reading server logs; requests silently defaulting to a worse model with no way to force a specific one.

**Interview questions**: Q68-71, Q74 in `INTERVIEW_GUIDE.md`.

---

## `deployment/streamlit_app.py`

**Purpose**: the demo UI — runs standalone (in-process model loading) or against the FastAPI service, switched by one environment variable.

- **`API_URL` branch, set at import time** — `os.environ.get("API_URL", "").rstrip("/")`. Empty string (falsy) means in-process mode; any URL means client mode. This single variable is the entire mode switch for the whole file — no other branch anywhere duplicates this decision.

- **`ensure_nltk_data()` called eagerly, guarded by `if not API_URL:`** — only needed in in-process mode, since client mode's preprocessing happens server-side in whatever process is running `api.py`. Called at module top level (i.e., the moment the script runs, which is when Streamlit first loads the page) specifically so the NLTK download cost — if it hasn't already happened in this process — lands during the app's expected "loading" window, not during a user's first click. This was a real bug found and fixed during deployment prep — see `DEVELOPER_GUIDE.md` §14.

- **`MODEL_OPTIONS` dict** — the UI-side equivalent of `api.py`'s `LOADERS`: maps each model key to `(display_name, loader_fn, predictor_fn)`.

- **`_load(key)`**, decorated `@st.cache_resource` — loads one model, cached per Streamlit server process. Without this decorator, Streamlit's rerun-the-whole-script-on-every-interaction model would reload model weights from disk on every single button click, which is unnecessary latency for weights that never change between requests.

- **`_available_locally()`** — tries `_load()` for every key in `MODEL_OPTIONS`, keeping only the ones that succeed, silently skipping the rest (`except Exception: continue`) — the UI-side counterpart to `api.py`'s per-loader try/except, producing the same "gracefully degrade to what's actually available" behavior in the standalone UI.

- **Main body** — resolves `choices` (either from the API's `/models` response, or from `_available_locally()`), shows a warning if nothing's available at all, otherwise renders a model-selector dropdown + text input + "Check" button, and on click either POSTs to `/predict` or calls the local predictor function directly, then renders the result (red/green status box + a toxicity-score metric if the model provided one).

- **Fallacy tab** (Phase 7, `st.tabs`) — a second tab alongside toxicity, with its own model selector (baseline vs. structure-aware — both exposed, not just the more accurate one, since the point is letting a user directly feel the accuracy/robustness trade-off from Phases 4-6 rather than a UI silently deciding it for them), and a caption showing the structure-aware model's actual masked input when that variant is selected.

**Bugs this file prevents**: reloading model weights on every UI interaction; the NLTK-download-on-first-click latency/robustness issue; a UI that crashes outright if one of the three models isn't present, instead of just not offering it as an option; (found via this phase's own real browser testing, not by inspection) `_load()` silently dropping the display name for non-classical models, which crashed `predict_transformer` — see `DEVELOPER_GUIDE.md` §28 for the full story and why it took an actual browser run, not a code read, to surface.

**Interview questions**: Q73, Q77-78 in `INTERVIEW_GUIDE.md`.

---

## `deployment/Dockerfile`

**Purpose**: containerizes the FastAPI service for Render (or any Docker-compatible host).

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "import nltk; [nltk.download(p, quiet=True) for p in [...]]"
COPY configs/ src/ deployment/ models/ ...
CMD ["uvicorn", "deployment.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

The NLTK-download `RUN` step is the one line worth explaining unprompted: it exists specifically to bake NLTK's corpora into the image at **build time**, rather than leaving `ensure_nltk_data()` to hit the network on the container's first real request — the same underlying bug as the Streamlit fix above, addressed differently because a Docker/Render deploy and a native HF Streamlit Space are genuinely different execution contexts (one has a build step to bake things into; the other doesn't).

`COPY` order matters for Docker layer caching: `requirements.txt` is copied and installed *before* the application code, so changing a source file doesn't invalidate the (slow) pip-install layer on a rebuild — only changing `requirements.txt` does.

**Phase 8 additions**: `RUN python -m spacy download en_core_web_sm` — same bake-in-at-build-time reasoning as the NLTK step directly above it, needed for the structure-aware fallacy model's masking step at request time. The four separate `RUN` steps (torch, requirements, NLTK, spaCy) are deliberately *not* merged into one, despite what a Docker linter will suggest — merging them would mean any future change to the spaCy/NLTK step invalidates and re-runs the slow pip-install layer too, which is exactly the caching benefit this file's `COPY` ordering already exists to preserve.

**`../.dockerignore`** (added in Phase 8, didn't exist before) — excludes `.git/`, the raw dataset, `results/`, notebooks, and specifically the experimental fallacy model variants (multi-seed baseline/structure-aware runs, the BERT-base backbone comparison) that `deployment/model_io.py` never actually loads. Before this existed, every build sent the entire project into the build context and `COPY models/ models/` would have shipped ~1.4GB of models with no deployment code path — caught by actually inspecting `models/`'s real disk usage before trusting the build, not by assumption.

**Interview questions**: Q77-78 in `INTERVIEW_GUIDE.md`; "why slim base image" (smaller attack surface and image size than the full `python` image, at the cost of needing to be aware some C-extension packages might need build tools not present in `-slim` — not an issue for this project's dependency set); Section K for the Phase 8 additions specifically.

---

## `scripts/combine_data.py`

**Purpose**: a one-off utility — concatenates the 18 raw Sensai parquet files into the single `data/combined_data.csv` every other file in the project reads from.

`combine()` globs `*.parquet` in `config.DATA_DIR`, reads each with only the two needed columns (`body`, `label` — not the dataset's other columns like `membership`/`authorChannelId`, which this project never uses), concatenates, writes one CSV. Deliberately kept as a standalone script rather than folded into `load.py`'s import-time logic: it's a one-time data-preparation step, not something that should re-run (and re-write a 316MB file) every time the package is imported.

---

## `scripts/build_comparison_table.py`

**Purpose**: Stage 6 — merges classical results (already on disk from `main.py`), plus RNN and DistilBERT results (from their respective metrics JSON files, produced by the Kaggle notebooks) into one comparison table.

`load_classical_rows()` reads `baseline_results.csv` and reshapes each row into the shared comparison schema (`model, family, accuracy, precision, recall, f1, params, notes`). `load_distilbert_row()` / `load_rnn_row()` each check whether their respective metrics JSON exists — **if not, they return a row with `None` metrics and a `notes` field explicitly saying "pending — [specific next step]"** rather than omitting the row or erroring. This was a deliberate choice made while DistilBERT/RNN results were still in progress on Kaggle: the comparison table script could run at any point in the project's timeline and produce an honest, complete-looking table that clearly shows what's done and what's still outstanding, rather than crashing or silently showing an incomplete table with no explanation.

**Bugs/gaps this file prevents**: a comparison table that's silently missing rows with no explanation of why, versus one that explicitly says what's pending and why.

---

## `scripts/run_lime_examples.py`

**Purpose**: runs LIME (`src/evaluation/explain.py`) against a handful of real held-out messages and saves both a terminal printout and an HTML visualization per example.

`pick_examples(n_per_class)` deliberately filters to messages between 4 and 20 words (`.str.split().str.len().between(4, 20)`) before sampling — LIME's perturbation-based explanation is most legible on short-to-medium messages; a one-word message has nothing to perturb, and a very long one produces an explanation with too many tokens to read at a glance. This filtering choice is exactly what surfaced the real finding described in `DEVELOPER_GUIDE.md` §9 (non-toxic messages among the "flagged" class) — short, readable examples were what made that pattern visible on manual inspection in the first place.

---

## `kaggle/toxic_chat_distilbert_finetune.ipynb`

**Purpose**: the actual notebook that trained the real DistilBERT model reported in the results table. Self-contained — reimplements the fixed `balanced_sample` logic inline rather than importing `src/`, since Kaggle can't see this repo's local filesystem.

Cell-by-cell: `pip install -U transformers accelerate` (Kaggle's preinstalled versions had a `huggingface-hub` version mismatch against `transformers` discovered while first running this — upgrading both together resolved it) → import + GPU-count check → **defensive data loading**: `os.walk("/kaggle/input")` prints exactly what's mounted before attempting to glob for parquet/CSV files, with a fallback from parquet to CSV format and a clear error if neither is found. This defensiveness earned its keep in practice: the first real run's "Add Data" step attached the wrong resource (a *notebook's* output, `uetchy/toxic-chat-quicklook`, rather than the actual `uetchy/sensai` *dataset* — an easy mistake, since Kaggle's Add Data search mixes both types together) — the diagnostic `os.walk` print immediately made that visible instead of the run silently proceeding with the wrong (or zero) data. → clean + balanced sample (same fixed logic as `src/data/load.py`, shuffle included) → tokenize with `AutoTokenizer`, `max_length=64` → `TrainingArguments` with `fp16=torch.cuda.is_available()` and `per_device_train_batch_size=64` (double the local default of 32, since a T4 can comfortably handle a larger batch than M1's MPS backend) → train, timed with `time.perf_counter()` → save model + tokenizer + metrics JSON to `/kaggle/working/`.

**Interview questions**: Q54-56 in `INTERVIEW_GUIDE.md`; "how do you debug a notebook whose data mount is silently wrong" — the answer is literally in this notebook's design (print exactly what's mounted before trying to use it, don't assume).

---

## `kaggle/toxic_chat_rnn_finetune.ipynb`

**Purpose**: the notebook that trained the real, fixed RNN — the version of `src/models/rnn.py`'s logic that actually ran, plus a mid-project framework migration this notebook had to absorb.

Same defensive data-loading pattern as the DistilBERT notebook (intentionally identical — once the pattern proved its worth catching the wrong-Add-Data mistake once, it was reused rather than re-derived). Same fixed `balanced_sample` logic inline.

The tokenize/model cells differ meaningfully from `src/models/rnn.py`, and that difference is itself worth being able to explain: this notebook originally used `keras.preprocessing.text.Tokenizer` + `keras.utils.pad_sequences`, exactly mirroring `src/models/rnn.py` — and it failed immediately on Kaggle with `ModuleNotFoundError: No module named 'keras.preprocessing.text'`. Root cause: Kaggle's TensorFlow image ships **Keras 3**, which removed those two APIs outright (not renamed, not deprecated — gone). Fixed by rewriting the tokenize/pad step with `tf.keras.layers.TextVectorization`: adapt on train text only, determine `max_len` from the adapted train sequences, rebuild the layer a second time with that fixed `output_sequence_length` (so train and test produce identically-shaped tensors), and drop `Embedding`'s now-unnecessary `input_length` argument in favor of an explicit `tf.keras.Input(shape=(max_len,))` as the model's first layer (needed in Keras 3 for `model.summary()` to work before the model has been called on real data — omitting it produces an unbuilt model that can't report its own shape yet).

The final cell also saves `vectorize_layer.get_vocabulary()` to `vocabulary.json` — added after discovering (via `deployment/model_io.py`'s design work) that the originally-saved `model.keras` file had no accompanying vocabulary at all (§7 of `DEVELOPER_GUIDE.md`). This is the one piece of the RNN pipeline still not fully closed out: the fix is written and ready, but hasn't yet been re-run and re-downloaded as of this writing.

**Interview questions**: Q44, Q45 in `INTERVIEW_GUIDE.md`.

---

## `src/fallacy/data.py`

**Purpose**: LOGIC dataset loading — the fallacy-module equivalent of `src/data/load.py`, kept as a fully separate module since the two tasks share no loading logic beyond "read a CSV, encode a label column."

- **`FALLACY_LABELS` / `LABEL2ID` / `ID2LABEL`** — the 13 fallacy classes, sorted alphabetically for a deterministic ID assignment (matters for reproducibility: re-running the loader always produces the same label→ID mapping without needing to persist it separately).
- **`_load_split(filename, label_column)`** — the one shared implementation behind `load_train()`/`load_dev()`/`load_test()`/`load_climate_test()`. Takes `label_column` as a parameter specifically because `climate_test.csv` uses a different column name (`logical_fallacies`) than the `edu_*.csv` splits (`updated_label`) — discovered by inspecting the raw CSV headers directly rather than assuming schema consistency across files from the same source repo.
- Filters to rows whose label is actually in `LABEL2ID` (`df[label_column].isin(LABEL2ID)`) — defensive against any stray/malformed label value in the raw data silently becoming a wrong integer downstream.

**Bugs this file prevents**: a silent column-name mismatch on the climate challenge set (verified directly against the raw CSV before writing the loader, not assumed from the paper's description); label values outside the known 13 classes propagating as undefined behavior instead of being filtered out explicitly.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `src/fallacy/train.py`

**Purpose**: DistilBERT/BERT fine-tuning for 13-way fallacy classification — same `Trainer`/`TrainingArguments` shape as `src/models/transformer.py`, adapted for a small, imbalanced, multi-class task.

- **`compute_metrics`** — macro-averaged precision/recall/F1, not the binary metrics the toxicity model uses. Macro treats every class equally regardless of frequency, which matters directly here: `equivocation` (39 examples) and `faulty generalization` (319 examples) are both in this dataset, and a micro/weighted average would let good performance on the large classes hide poor performance on the small ones.
- **`add_mask_tokens` parameter** — the fix for a real bug found during Phase 4 (`DEVELOPER_GUIDE.md` §24): `[MSK1]` isn't a real token to a pretrained tokenizer by default, so it shatters into 5 meaningless WordPiece fragments (`'[', 'ms', '##k', '##1', ']'`) with no learned meaning, and different mask IDs become indistinguishable after subword splitting. When `True`, registers `[MSK1]`...`[MSK61]` (61 = the highest mask ID actually used across the structure-distilled splits) as real vocabulary via `tokenizer.add_tokens()`, then calls `model.resize_token_embeddings(len(tokenizer))` so each new token gets a learnable embedding row. Gated behind a flag, not always-on, so the baseline (raw-text) runs are architecturally unaffected — the bug only existed on the structure-aware path, and keeping the baseline path untouched avoids re-litigating an already-validated result.
- **`output_dir` naming includes both `model_name` and `seed`** — a bug fixed mid-project: the original implementation hardcoded `results/fallacy_distilbert_run` regardless of which model/seed was training, which would have let a BERT-base run silently overwrite a DistilBERT run's checkpoint directory. Fixed to `results/fallacy_{model_name}_seed{seed}_run`.
- **`load_best_model_at_end=True` + `metric_for_best_model="f1_macro"`** — same checkpoint-selection fix already applied to the toxicity RNN (§7, `DEVELOPER_GUIDE.md`), for the same reason: without it, whatever epoch runs last gets saved, not the best one.

**Bugs this file prevents**: mask tokens fragmenting into meaningless subwords (the core Phase 4 bug); different experiment runs silently clobbering each other's saved checkpoints; saving a worse-than-best epoch's weights.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `src/fallacy/evaluate.py`

**Purpose**: confusion matrix, per-class report, and calibration analysis for the fallacy classifier — depth the binary toxicity model's evaluation never needed.

- **`predict(model, tokenizer, texts, ...)`** — batched inference under `torch.no_grad()`, returns both hard predictions (`argmax`) and full softmax probabilities — the probabilities are what calibration analysis needs; a bare prediction array can't distinguish "correctly confident" from "correctly lucky."
- **`confusion_matrix_report`** — a 13-class confusion matrix (seaborn heatmap) plus `sklearn.classification_report` as both JSON and CSV. A 13-class problem hides far more in one aggregate F1 number than a 2-class one does; this is what actually shows *which* fallacy types the model conflates.
- **`expected_calibration_error` / `reliability_diagram`** — bins predictions into confidence deciles, computes the weighted gap between confidence and actual accuracy per bin (ECE), plots a reliability diagram. Not present anywhere in the toxicity pipeline — added specifically because the OOD result needed a way to distinguish "the model is more often wrong" from "the model is wrong *and doesn't know it*," which only calibration analysis (not accuracy alone) can show.

**Bugs this file prevents**: a JSON serialization crash from `numpy.float32` objects not being natively JSON-serializable (fixed by explicit `float()` casts in the calibration bin stats) — a small but real bug caught on the first real run, not a hypothetical.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `src/fallacy/structure.py`

**Purpose**: structure distillation — the simplified approximation of Jin et al.'s coreference+SBERT masking pipeline, central to the whole extension's hypothesis test (full reasoning in `DEVELOPER_GUIDE.md` §23).

- **`distill_structure(text, nlp)`** — runs spaCy NER + POS tagging, collects maskable spans (named entities first, then remaining `NOUN`/`PROPN`/`ADJ`/`NUM` tokens not already covered by an entity), assigns each *unique lowercased lemma* a mask ID in order of first appearance, and rebuilds the text left-to-right substituting each span for its mask token. Repeated mentions of the same word share the same mask ID — a lemma-matching approximation of true coreference resolution, verified directly against the paper's own worked example and against a real circular-reasoning case from the dataset (`"...ban Hummers... so we should not ban Hummers"` → both mentions correctly collapse to `[MSK1]`).
- **`CONTENT_POS = {"NOUN", "PROPN", "ADJ", "NUM"}`** — the content/structure split this file (and, by reuse, `paraphrase.py`) is built around: these get masked; connectives, quantifiers, negation, and verbs don't.

**What this deliberately doesn't do**: distinguish single-occurrence content words (which the paper's coreference-based approach would leave untouched) from repeated/coreferent spans (which it masks) — this version masks *all* content words uniformly. Named as the leading explanation for Phase 4's negative accuracy result, not hidden as an unexplained gap.

**Bugs this file prevents**: none, in the sense of correctness bugs — the honest limitation here isn't a bug, it's a scoped simplification, explicitly documented as such rather than silently passed off as equivalent to the paper's method.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `src/fallacy/paraphrase.py`

**Purpose**: structure-preserving paraphrase generation for the Phase 5 robustness test — reuses `structure.py`'s exact content/structure split so the paraphrase can't accidentally change whether the fallacy is actually present.

- **`_wordnet_synonym(lemma, spacy_pos, rng)`** — restricted to the **first (most frequent) WordNet sense only**, not pooled across all senses. A real bug found during development: pooling across all senses picked up wildly wrong meanings (`good`→`ripe`, `bad`→`regretful`, `better`→`expert`) because WordNet groups unrelated senses of the same word under one entry.
- **`ENTITY_SUBSTITUTES`** — small fixed pools (names, countries, organizations) for named entities, since WordNet has no synonyms for proper nouns.
- **`paraphrase_structure_preserving(text, nlp, seed)`** — two-pass design, the second pass fixing a real bug: spaCy's NER doesn't always tag every mention of the same entity consistently within one document (e.g. "Hummers" caught as PERSON once, missed the second time in the same sentence), which broke exactly the repeated-term structure that matters most for circular-reasoning paraphrases. The second pass re-scans every token and applies the same replacement to any exact text match, regardless of whether NER caught it that specific occurrence.

**Known, documented residual limitation**: the first-sense heuristic reduces but doesn't eliminate sense drift (`roommate`→`roomy`, `government`→`regime`) — a fully faithful fix needs contextual word-sense disambiguation or an LLM, both explicitly out of scope for a free, local, no-external-API paraphraser (a deliberate project-wide choice — no LLM dependency anywhere in this extension).

**Bugs this file prevents**: sense-collision garbling meaning (fixed); inconsistent repeated-entity substitution silently breaking the exact structure the test is designed to probe (fixed).

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `src/fallacy/unsupervised.py`

**Purpose**: Phase 4.5 — clustering and topic-modeling validation that doesn't depend on the supervised classifier's outcome at all, an independent check on the same structure-vs-content hypothesis.

- **`get_embeddings(texts, model_name)`** — mean-pooled last-hidden-state embeddings from a *generic, not fine-tuned* pretrained encoder. Deliberately reuses `transformers`/`torch` (already project dependencies) instead of adding `sentence-transformers` as a new one — a plain `AutoModel` + attention-masked mean pooling gets a usable sentence embedding without a new dependency.
- **`cluster_and_score`** — K-means (k=13, matching the true class count) scored against true labels via normalized mutual information and adjusted Rand index — both label-agnostic clustering-quality metrics, appropriate here since K-means itself never sees the labels; they're only used afterward to *score* how well the unsupervised structure recovered them.
- **`topic_model` / `topic_fallacy_crosstab`** — sklearn `LatentDirichletAllocation` over the raw training text, then a chi-square test of independence between topic assignment and true fallacy label — a confound check: if certain topics correlate strongly with certain fallacy types in this small dataset, a classifier could be learning a topic shortcut rather than real fallacy structure, and that's worth knowing regardless of which way it points.

**Bugs this file prevents**: none directly — this is an analysis/validation module, not a correctness-critical path; its value is in the honesty of what it reveals (a real topic-fallacy confound, partially attributable to the dataset's quiz-question phrasing format — `DEVELOPER_GUIDE.md` §25) rather than in preventing a specific failure mode.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `train_fallacy.py`

**Purpose**: the fallacy module's entry point, mirroring `train_transformer.py`'s shape — same "portable script, CLI flags map onto an importable function" pattern.

- **`--train-csv`/`--dev-csv`/`--test-csv` overrides** — lets the same script train on either the raw LOGIC splits (default, via `src/fallacy/data.py`'s loaders) or the structure-distilled CSVs (Phase 3's output) without touching `data.py`'s canonical loaders at all. This is what lets `run_phase4_experiments.py` drive both the baseline and structure-aware conditions through one training entry point instead of maintaining two near-duplicate scripts.
- **`--save-model-dir`** — extracts and saves *only* the final model weights + tokenizer via `save_pretrained()`, deliberately separate from the Trainer's own checkpoint directory (which also contains `optimizer.pt` — the AdamW momentum/variance state, roughly 2x the model's own size, needed only for resuming training, useless for inference/deployment). A real disk-usage issue caught in practice: the first fallacy training run left a 767MB checkpoint directory behind, of which only 255MB was the actual usable model.
- **`--metrics-out`** — writes dev/test metrics as JSON, the input format `analyze_phase4_results.py` aggregates across seeds.

**Bugs this file prevents**: shipping bloated training-checkpoint directories (with unusable optimizer state) as if they were deployable model artifacts, instead of the lean, inference-ready extraction `--save-model-dir` produces.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `evaluate_fallacy.py`

**Purpose**: Phase 1 driver — runs `src/fallacy/evaluate.py`'s confusion matrix/calibration analysis on both the in-domain test set and the out-of-domain LogicClimate set, in one pass, so both live in the same evaluation artifact rather than being run and compared manually.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `apply_structure_distillation.py`

**Purpose**: Phase 3 driver — applies `src/fallacy/structure.py`'s masking to all four LOGIC splits (train/dev/test/climate), saving new CSVs alongside the originals. Reports average word count before/after per split, a quick sanity check that masking substitutes tokens (roughly 1:1 word count) rather than deleting or duplicating content.

The output CSVs are gitignored, matching the project's existing convention for `data/*.csv` — regenerable from this one deterministic script rather than committed as static files.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `run_phase4_experiments.py`

**Purpose**: orchestrates the multi-seed baseline-vs-structure-aware training batch (Phase 4) — 3 seeds each, baseline on raw text, structure-aware on Phase 3's masked text with `--add-mask-tokens` set.

Deliberately skips retraining the baseline for seed=42, reusing the already-trained `models/fallacy_distilbert` — since it was trained with the same default seed before this multi-seed structure existed, retraining it would just burn ~10 minutes reproducing an already-correct result.

**Sequencing note (not in the code, but a real operational decision)**: run sequentially, not in parallel, deliberately — two simultaneous CPU-bound training jobs on the same machine would just slow each other down via CPU contention rather than finishing faster, and (learned earlier in this same project, with the RNN work) simultaneous heavy processes on a laptop are also where memory-pressure crashes tend to happen.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `analyze_phase4_results.py`

**Purpose**: the statistical rigor layer on top of Phase 4's raw numbers — aggregates the multi-seed results, and runs a **paired bootstrap** on the seed=42 baseline-vs-structure-aware pair.

- **`paired_bootstrap`** — resamples the 300-example test set with replacement 1,000 times; for each resample, computes both models' macro-F1 *on that same resampled set* and records the delta. The 95% CI is the 2.5th/97.5th percentile of that delta distribution — the standard way to ask "given how small this test set is, how much should I trust the sign and magnitude of this specific gap" without needing a parametric assumption about the metric's sampling distribution.
- **`ensure_seed42_baseline_metrics`** — generates a metrics JSON for the pre-existing `models/fallacy_distilbert` checkpoint (which predates this experiment's file-naming convention) by running inference directly, so it can be aggregated uniformly alongside the other seeds without a special case in the aggregation logic itself.

**Bugs/gaps this file prevents**: reporting a single point-estimate delta (e.g. "-3 points") from a 300-example test set as if it were a settled result, without any indication of how much that number could plausibly move under a different random test sample.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `run_phase4_5_unsupervised.py`

**Purpose**: Phase 4.5 driver — embeds the test set both ways (raw text, structure-distilled text), clusters and scores both, runs the topic-confound check on the training text, and saves t-SNE visualizations of both embedding spaces colored by true fallacy label (a genuinely useful qualitative complement to the numeric NMI/ARI scores — "does raw text visually separate by fallacy type better than masked text" is easier to see than to infer from two similar-looking NMI numbers alone).

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `run_phase5_paraphrase_invariance.py`

**Purpose**: Phase 5 driver — generates paraphrases of the test set, gets both models' predictions on original vs. paraphrased input, computes flip rates.

Worth noting explicitly in the code's own docstring (and here): the structure-aware model's flip rate is measured on *masked paraphrases* (the paraphrase, then run through `structure.py`'s masking again), not raw paraphrases — since that model's actual input at inference time is always the structure-distilled form. This is what makes the two flip-rate numbers a fair comparison of "how each model actually behaves in practice," not an apples-to-oranges measurement.

Saves qualitative flip examples (`baseline_flip_examples.csv`) alongside the aggregate flip rate — the aggregate number says *how much* the baseline is surface-sensitive; the examples (e.g. the "French"→"Canadians" case, `DEVELOPER_GUIDE.md` §26) are what make that concrete and reproducible rather than an abstract statistic.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `src/fallacy/explain.py`

**Purpose**: LIME explainability for the fallacy models — `src/evaluation/explain.py`'s exact pattern, adapted for a 13-class transformer instead of a binary classical model.

- **`build_predict_fn(model, tokenizer)`** — same contract as the toxicity version: a closure LIME can call with a list of perturbed raw strings, returning class probabilities. Reuses `src/fallacy/evaluate.py`'s `predict()` directly rather than reimplementing batched inference a second time.
- **`explain(text, model, tokenizer, ..., top_labels=1, num_samples=500)`** — `top_labels=1` explains only the model's actual top prediction for each instance (LIME's standard multi-class usage — explaining all 13 classes per example would be slow and mostly uninformative for classes the model didn't predict). `num_samples=500`, down from LIME's default 5000 — a deliberate trade-off, since this is a qualitative complement to Phase 4/5's statistically rigorous numbers, not itself a load-bearing quantitative result, so trading perturbation density for CPU speed is acceptable here in a way it wouldn't be for, say, the bootstrap CI in `analyze_phase4_results.py`.

**Bugs this file prevents**: none new — inherits the same "explain the exact function that's actually deployed" discipline as `src/evaluation/explain.py` (§9, `DEVELOPER_GUIDE.md`).

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

## `run_fallacy_lime_examples.py`

**Purpose**: Phase 6 driver — runs LIME on the same 5 real test examples through both the baseline and structure-aware models, printing and saving both explanations side by side.

- **`is_mask_or_structural(token)`** — a lightweight heuristic (regex match for `[MSKn]` variants, plus a small fixed set of connective/quantifier words) used only for a summary tally, not for any modeling decision — classifies each LIME-attributed token as "structural" or "content" so the script can report an aggregate hit-rate comparison (baseline 1/49, structure-aware 22/49) alongside the full per-example printout.
- Runs the structure-aware model on `distill_structure(text)` of the *same* underlying example the baseline explains on raw text — so the two explanations are genuinely comparable (same argument, same true label), not explanations of two unrelated inputs.

**Interview questions**: Section K, `INTERVIEW_GUIDE.md`.

---

*Every file above maps to real, current code — cross-reference against the actual source before an interview to make sure nothing has drifted since this was written.*
