# Toxic Chat Detector

Binary toxicity/moderation classification on **7.7M real livestream chat messages** — from a fixed classical TF-IDF baseline through a fine-tuned DistilBERT transformer, deployed as a live multi-model API + UI. Extended with a second module, **logical fallacy detection**, built around a specific, testable hypothesis (is fallacy classification a semantics problem or a structure problem?) rather than just adding another classifier — see [Logical Fallacy Detection](#logical-fallacy-detection-extension) below.

This project started as a course sentiment-analysis assignment. It was rebuilt from the ground up: the original notebooks had a MultinomialNB smoothing parameter tuned to 1,500,000 (a value so large it made the model ignore the actual word counts), an RNN validation split that silently leaked class order, and a results plot with hand-typed accuracy numbers after the real training history was lost. Finding and fixing those, then extending the project into a proper classical → deep learning → transformer comparison with a deployed demo, is the actual story here — see [`DEVELOPER_GUIDE.md`](DEVELOPER_GUIDE.md) for the full account.

## Motivation

Livestream platforms (Twitch, YouTube) moderate chat at a volume no human team can review manually. This project asks a narrower, testable version of that problem: **given a chat message, would a moderator have deleted or hidden it?** — framed as supervised binary classification on real moderation actions, not a synthetic toxicity label.

It's also, deliberately, a vehicle for comparing approaches on identical data and identical splits: the same 200k-row sample and the same train/test split feed eight classical models, a SimpleRNN, and a fine-tuned DistilBERT, so the differences in the results table are actually attributable to the model, not to inconsistent data handling.

## Features

- **8 classical models** (Logistic Regression, Multinomial Naive Bayes, Decision Tree, Random Forest, LinearSVC, SGD-SVM, XGBoost, LightGBM) on TF-IDF features, with a majority-class baseline and stratified 5-fold CV for every model.
- **A fixed SimpleRNN baseline** — rebuilt from the original buggy notebook with the class-leakage bug, an architecture bug, and a data-fabrication issue all fixed (details in `DEVELOPER_GUIDE.md`).
- **A fine-tuned DistilBERT transformer**, trained on Kaggle (T4×2, fp16), same data and split as everything else.
- **LIME explainability** on the classical model, run against real predictions — including a genuine finding about *why* accuracy has a hard ceiling on this task (see Results below).
- **A multi-model FastAPI + Streamlit deployment** that serves whichever trained models are actually present, with graceful per-model fallback (one model failing to load doesn't take the service down).
- **Two self-contained Kaggle notebooks** for the GPU-bound training runs (DistilBERT, RNN), built to run unmodified whether GPU is attached or not.

## Dataset

[**Sensai: Toxic Live Chat Dataset**](https://www.kaggle.com/datasets/uetchy/sensai) (Yasuaki Uechi, 2021) — YouTube VTuber livestream chat messages, labeled by real moderator action.

| | |
|---|---|
| Raw size | 7,700,072 messages (`body`, `label`) |
| Labels | `deleted`, `hidden` → **flagged** (1); `nonflagged` → **0** |
| Working sample | 200,000 messages (100k/class, balanced, shuffled) |
| Split | 80/20 train/test, stratified, seed 42 — identical across every model |

## Architecture

```mermaid
flowchart TD
    A[("Sensai Dataset\n7.7M chat messages")] --> B["Clean + dedupe\n+ balanced sample"]
    B --> C["Train/Test split\n80/20, stratified, seed=42"]

    C --> D["Classical pipeline\nTF-IDF (train-only fit)"]
    C --> E["RNN pipeline\nTextVectorization"]
    C --> F["DistilBERT pipeline\nraw text + WordPiece tokenizer"]

    D --> G["LR · NB · DT · RF\nLinearSVC · SGD · XGBoost · LightGBM"]
    E --> H["SimpleRNN x3 + Dropout"]
    F --> I["Fine-tuned DistilBERT\n(Kaggle T4x2, fp16)"]

    G --> J["Results table +\nLIME explainability"]
    H --> J
    I --> J

    J --> K["Best model per family saved\nmodels/model_bundle.joblib · models/distilbert/"]
    K --> L["FastAPI (/predict, /models, /health)\n+ Streamlit UI"]
    L --> M[["Live deploy\nHF Spaces / Render"]]
```

## Models compared

| Model | Family | Where it runs |
|---|---|---|
| Logistic Regression, MultinomialNB, Decision Tree, Random Forest, LinearSVC, SGD-SVM, XGBoost, LightGBM | Classical (TF-IDF) | Locally, CPU, `python main.py` |
| SimpleRNN (3-layer, fixed) | Deep learning | Kaggle notebook (GPU optional — model is small) |
| DistilBERT (fine-tuned) | Transformer | Kaggle notebook (GPU, fp16) |

## Results

Real numbers, same 200k-row sample, same split, built by `scripts/build_comparison_table.py` → [`results/comparison_table.csv`](results/comparison_table.csv):

| model | family | accuracy | precision | recall | f1 |
|---|---|---|---|---|---|
| **distilbert** | transformer | 0.676 | 0.749 | 0.531 | **0.621** |
| simple_rnn | deep_learning | 0.646 | 0.708 | 0.499 | 0.585 |
| logistic_regression | classical | 0.621 | 0.726 | 0.390 | 0.507 |
| linear_svm | classical | 0.620 | 0.727 | 0.383 | 0.502 |
| multinomial_nb | classical | 0.604 | 0.768 | 0.299 | 0.430 |
| lightgbm | classical | 0.593 | 0.741 | 0.285 | 0.412 |
| xgboost | classical | 0.583 | 0.754 | 0.248 | 0.373 |
| sgd_svm | classical | 0.583 | 0.747 | 0.250 | 0.374 |
| random_forest | classical | 0.548 | 0.784 | 0.132 | 0.226 |
| decision_tree | classical | 0.503 | 0.691 | 0.011 | 0.022 |
| majority_baseline | — | 0.500 | 0.000 | 0.000 | 0.000 |

The ranking is exactly the expected capacity order — **DistilBERT > RNN > Logistic Regression** — and DistilBERT's gain over the best classical model is concentrated in recall (0.531 vs 0.390), not precision, meaning the transformer catches genuinely more flagged messages rather than just being more confident about the easy ones.

**Why nothing reaches 85%+**: LIME explanations on real predictions (`results/lime_examples/`) show that a meaningful share of "flagged" messages aren't toxic language at all — spam, off-topic, or policy-based removals with no lexical toxicity signal at all. "Flagged" here means *any* moderator action, not toxicity specifically, so there's a real ceiling on what a text-only model can capture, independent of model capacity. Full writeup in `DEVELOPER_GUIDE.md`.

## Live demo

FastAPI + Streamlit are built, tested, and multi-model (serves whichever of classical/RNN/DistilBERT are present, with automatic fallback). Public deployment is in progress — this section will carry the live link once it's up. In the meantime:

```bash
streamlit run deployment/streamlit_app.py
```

## Logical Fallacy Detection (extension)

A second module extending the moderation platform beyond toxicity: 13-way classification of logical fallacies (ad hominem, circular reasoning, false causality, etc.), fine-tuned on [Jin et al.'s LOGIC dataset](https://aclanthology.org/2022.findings-emnlp.532/) (2,449 examples from quiz/education sources, plus LogicClimate — 1,079 climate-news examples — as an out-of-domain challenge set).

The central question this module investigates: **is fallacy detection a semantics problem or a structure problem?** A model could learn to associate certain topics/vocabulary with certain fallacy labels (a shortcut that wouldn't generalize), or it could learn to recognize the underlying argument *structure* independent of what the argument is actually about. Five experiments test this directly, each an independent angle on the same question:

| # | Experiment | Finding |
|---|---|---|
| 1 | Baseline eval (DistilBERT, in-domain + OOD) | 57.7% accuracy / 49.5% F1-macro in-domain; collapses to 14.7%/12.2% on out-of-domain LogicClimate, with calibration also degrading sharply (ECE 0.058 → 0.264) |
| 2 | Backbone comparison | BERT-base beats DistilBERT by 6.6 F1 points (56.1% vs 49.5%) — capacity matters, consistent with the paper's own finding |
| 3 | Structure distillation | spaCy-based content-word masking (simplified stand-in for the paper's coreference+SBERT pipeline) — strips topic-specific nouns/entities, keeps connectives/quantifiers/negation intact |
| 4 | Structure-aware vs. baseline (multi-seed + bootstrap CI) | Structure-aware **underperforms** baseline by ~3 F1 points, consistently across 3 seeds — opposite of the hypothesis. Bootstrap 95% CI on the delta is [-7.8%, +3.7%] (crosses zero at N=300, not statistically conclusive) |
| 5 | Paraphrase-invariance robustness test | Structure-aware is **~6x more stable** under content-word paraphrasing (2.3% vs 13.7% prediction flip rate) — confirms the hypothesis on robustness even though accuracy went the other way |

**The honest synthesis**: the simplified masking loses real accuracy-relevant signal (it strips every content word, not just repeated/coreferent spans the way the paper's fuller pipeline does), but it does succeed at the one thing it was actually built to test — forcing predictions to depend on argument structure rather than surface wording. Full methodology, the real bug that was caught and fixed along the way (`[MSK1]` wasn't a registered token and was silently shattering into meaningless subwords), and the complete numbers are in [`DEVELOPER_GUIDE.md`](DEVELOPER_GUIDE.md).

A sixth experiment makes this visible, not just numeric: LIME explanations on 5 real test examples show baseline's top-attributed tokens are actual content words (*dumb*, *hoax*, *summer*, *chocolate*) 98% of the time, while structure-aware's top-attributed tokens are mask placeholders and connectives (*because*, *is*, *of*) 45% of the time — the same finding Phases 4/5 measured numerically, now visible token-by-token.

```bash
# Baseline
python train_fallacy.py --epochs 5 --cpu

# Backbone comparison
python train_fallacy.py --model-name bert-base-uncased --cpu

# Evaluation (confusion matrix, OOD transfer, calibration)
python evaluate_fallacy.py

# Structure distillation + the full multi-seed/unsupervised/robustness pipeline
python apply_structure_distillation.py
python run_phase4_experiments.py
python analyze_phase4_results.py
python run_phase4_5_unsupervised.py
python run_phase5_paraphrase_invariance.py
python run_fallacy_lime_examples.py

# Serve it — the same API/UI now also serve the fallacy module (Phase 7)
uvicorn deployment.api:app --reload --port 8000   # POST /fallacy/predict, GET /fallacy/models
streamlit run deployment/streamlit_app.py          # "Logical Fallacy Detection" tab
```

## Project structure

```
main.py                      # Stage 1-2 entry point: classical baselines, full pipeline
train_transformer.py         # DistilBERT entry point (local MPS or Kaggle CUDA)
train_fallacy.py             # Fallacy classifier entry point (baseline or structure-aware)
evaluate_fallacy.py          # Confusion matrix, OOD transfer, calibration for the fallacy model
apply_structure_distillation.py  # Phase 3: spaCy content-word masking over all LOGIC splits
run_phase4_experiments.py    # Multi-seed baseline vs structure-aware training batch
analyze_phase4_results.py    # Bootstrap CI on the baseline/structure-aware F1 delta
run_phase4_5_unsupervised.py # Clustering + topic-confound validation
run_phase5_paraphrase_invariance.py  # Structure-preserving paraphrase robustness test
configs/config.py            # paths, seeds, sample sizes, hyperparameters — single source of truth
src/
  data/load.py                # load, clean, class-balanced sample (label-based, not positional), encode
  data/preprocess.py          # text cleaning for classical models (stem+lemmatize, stopwords)
  features/vectorizers.py     # TF-IDF / Count / Hashing
  models/classical.py         # 8 classical models + tuned MultinomialNB
  models/rnn.py                # fixed SimpleRNN
  models/transformer.py       # DistilBERT fine-tuning (HF Trainer)
  evaluation/metrics.py       # majority baseline, stratified CV, results table
  evaluation/explain.py       # LIME
  fallacy/
    data.py                    # LOGIC dataset loading, label encoding
    train.py                   # DistilBERT/BERT fine-tuning for 13-way fallacy classification
    evaluate.py                 # confusion matrix, per-class report, calibration (ECE)
    structure.py                 # spaCy-based content-word masking (structure distillation)
    paraphrase.py                 # WordNet/entity-pool paraphrase generator, structure-preserving
    unsupervised.py                # embedding clustering + LDA topic modeling
deployment/
  api.py                       # FastAPI, multi-model registry with graceful fallback
  streamlit_app.py             # UI, in-process or via API_URL
  model_io.py, inference.py    # model loading + prediction logic per model family
  Dockerfile                   # for Render / any Docker host
kaggle/                        # self-contained notebooks for GPU-bound training (DistilBERT, RNN)
notebooks_archive/             # original exploratory notebooks, preserved as-is for provenance
scripts/                        # one-off utilities: data combining, comparison table, LIME runner
results/                        # real results tables, metrics, LIME HTML output, fallacy eval artifacts
```

## Installation

```bash
git clone https://github.com/mayank2309jha/toxic-chat-detector.git
cd toxic-chat-detector
pip install -r requirements.txt
```

Download [the dataset](https://www.kaggle.com/datasets/uetchy/sensai) into `data/` (parquet files), then:

```bash
python scripts/combine_data.py   # combines the parquet files into data/combined_data.csv
```

## Running locally

```bash
# Classical baselines — trains all 8 models + saves the best one
python main.py
# faster first pass:
python main.py --sample-per-class 20000 --tfidf-features 2000

# DistilBERT (works on CPU/MPS locally, or paste into the Kaggle notebook for GPU)
python train_transformer.py --sample-per-class 500 --epochs 3

# Build the classical+RNN+DistilBERT comparison table
python scripts/build_comparison_table.py

# LIME explanations on real predictions
python scripts/run_lime_examples.py

# Serve it
uvicorn deployment.api:app --reload --port 8000
streamlit run deployment/streamlit_app.py
```

RNN and DistilBERT training run on Kaggle via `kaggle/toxic_chat_rnn_finetune.ipynb` and `kaggle/toxic_chat_distilbert_finetune.ipynb` — self-contained, GPU-optional for the RNN.

## Future work

- Live public deployment (HF Spaces / Render) — in progress.
- Zero-shot LLM baseline as an additional comparison row (optional; see `DEVELOPER_GUIDE.md` for why it's scoped as optional, not required).
- Serve the RNN in production once its `TextVectorization` vocabulary is re-exported from Kaggle (the saved model currently lacks it — documented in `DEVELOPER_GUIDE.md`).
- Push the built, locally-verified image (Phase 8: Docker build tested, 1.95GB, all endpoints confirmed working) to Render or HF Spaces — needs deploy-platform account access this environment doesn't have.
- A faithful (not simplified) replication of the paper's coreference-based structure distillation and NLI-hypothesis-matching architecture — the current simplified version's accuracy gap versus baseline is likely explained by both of these being absent (see `DEVELOPER_GUIDE.md`).

## Docs

- [`DEVELOPER_GUIDE.md`](DEVELOPER_GUIDE.md) — full architecture, every design decision and trade-off, data flow, what broke and why.
- [`CODE_WALKTHROUGH.md`](CODE_WALKTHROUGH.md) — file-by-file: what each function does, why, and what it prevents.
- [`INTERVIEW_GUIDE.md`](INTERVIEW_GUIDE.md) — 151 project-specific interview questions with answers.
