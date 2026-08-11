# Interview Guide

151 project-specific questions with answers, organized by topic. Written to be re-read before an interview, not memorized verbatim — the goal is to internalize the *reasoning*, since a good interviewer will follow up on any answer.

---

## A. Project framing

**1. What does this project actually do?**
Binary classification of livestream chat messages as "flagged" (deleted/hidden by a moderator) or "nonflagged" — a real moderation-action label, not a synthetic toxicity score. Compares classical ML, an RNN, and a fine-tuned transformer on identical data and splits, with a deployed multi-model API + UI.

**2. Why do you call it "toxicity/moderation detection" and not "sentiment analysis"?**
The original coursework called it sentiment analysis, but there's no positive/neutral/negative granularity anywhere — it's binary flagged/nonflagged based on real moderator action. Calling it sentiment analysis undersold and mislabeled what it actually is.

**3. What's the dataset?**
Sensai (Kaggle, uetchy, 2021) — 7.7M YouTube VTuber livestream chat messages with `body` and `label` columns, label being `deleted`/`hidden`/`nonflagged` based on real moderator actions.

**4. Why binary and not multi-class (e.g., spam/toxicity/off-topic separately)?**
The dataset only labels *whether* a message was moderated, not *why*. Recovering the "why" would need a different, more granularly-labeled dataset — noted as a real limitation, not solved here (see the LIME finding, Q52).

**5. What was the biggest technical challenge?**
Not the modeling — the original notebooks had real, uncaught bugs (fabricated results data, a broken hyperparameter search, a data-leakage bug) that had to be found and fixed before any of the new work could be trusted. That archaeology is arguably the most defensible technical work in the project.

**6. If you had to describe this project in one sentence to a recruiter?**
"I found and fixed real bugs in a coursework NLP project — including fabricated results data — then rebuilt it into a classical-to-transformer model comparison with a live deployed demo."

**7. What would you do differently if starting over?**
Set up the `src/` package structure and fixed data pipeline from day one instead of starting in notebooks — the notebook-driven original development is exactly what let bugs like the DT/RF feature-overwrite (Q29) go unnoticed.

**8. What's the single most impressive technical finding in this project?**
That fixing the RNN's data-shuffling bug flipped its symptom from "validation accuracy impossibly exceeds training accuracy" to "textbook overfitting" — i.e., the fix didn't just change a number, it changed the *shape* of the problem in a way that's independently verifiable as correct (Q39).

---

## B. Data & preprocessing

**9. Why 200,000 rows out of 7.7M?**
A deliberately-scoped sample, balanced 100k/class — large enough for stable, trustworthy metrics (the CV mean tracks the held-out score closely for every classical model) while keeping classical training under a minute and transformer fine-tuning under 20 minutes on free GPU. Full dataset training would cost far more compute for diminishing returns on a binary task.

**10. Why balance the classes at all — the real-world flagged/nonflagged ratio isn't 50/50?**
Balancing during training avoids the model trivially learning to predict the majority class, which is especially important with several classical models (DT/RF, Q29) that already show a tendency to collapse toward majority-class prediction even under balanced training. In production you'd calibrate the decision threshold against the real class prior separately from how you trained.

**11. Walk me through the balanced sampling function.**
Filters the dataframe by the actual `label` value into flagged/nonflagged subsets, samples `n_per_class` from each with a fixed seed, concatenates, then shuffles the concatenated result. The label-based filter (not positional) and the post-concatenation shuffle are both fixes for real bugs found in the original code (Q37, Q40).

**12. What was the positional-split bug?**
The original RNN notebooks split flagged/nonflagged using `df.iloc[:len(df)//2]` / `df.iloc[len(df)//2:]` — first half/second half of rows by position, not by the `label` column. That silently produces wrong classes unless the dataframe happens to already be sorted by label.

**13. Why does the sample get shuffled after concatenation, specifically?**
Because Keras' `validation_split` slices an unshuffled *tail* of the input array as validation data. If the data is built by concatenating a flagged block then a nonflagged block and never shuffled, that tail slice is compositionally different from the training portion — which is the root cause traced for the original RNN's impossible validation-exceeds-training-accuracy result (Q39).

**14. What text cleaning does the classical pipeline do?**
Lowercase, strip non-word characters (keep commas), strip digits, strip non-ASCII, expand contractions, NLTK tokenize, remove stopwords, stem + lemmatize (both, chained).

**15. Why stem *and* lemmatize? Isn't that redundant?**
It's the original pipeline's choice, kept because it's harmless for a bag-of-words model — lemmatizing first (dictionary-aware root form) then stemming (further truncation) just concentrates count signal onto fewer distinct tokens, which a linear/tree model over sparse counts benefits from. It would be a wasted step for a subword-tokenizer model (see Q16).

**16. Why doesn't DistilBERT use the same preprocessing as the classical models?**
DistilBERT's tokenizer is a subword tokenizer pretrained on natural, cased, unstemmed text. Feeding it stemmed root-forms actively destroys information the tokenizer's vocabulary was built to exploit. Heavy normalization helps sparse bag-of-words features and hurts subword-tokenizer models — this project deliberately branches preprocessing by model family instead of using one pipeline for everything.

**17. Why NLTK and not spaCy?**
The original notebooks used NLTK; kept for continuity and because nothing in this pipeline needs spaCy's heavier dependency-parse/NER features — tokenization, stopwords, and stemming/lemmatization are all NLTK covers well.

**18. How do you handle NLTK's data downloads at runtime, and why does that matter?**
Lazily, via `ensure_nltk_data()`, guarded by a module-level flag so it only downloads once per process. This mattered for deployment specifically — see Q77.

**19. What happens to a message that's empty after cleaning (e.g., all emoji)?**
`preprocess_text()` returns an empty string for `NaN` or whitespace-only input; downstream, TF-IDF just produces an all-zero feature vector for it. Not specially handled beyond that — a documented, minor edge case, not something observed to matter in practice on this dataset.

**20. Is there any risk of data leakage between train and test?**
Checked and fixed one real instance: the original notebooks fit `TfidfVectorizer` on the *full* dataset before splitting into train/test, leaking test-set vocabulary/IDF statistics into a supposedly-unseen vectorizer. Fixed by fitting only on the training split and calling `.transform()` (not `.fit_transform()`) on test.

**21. Why stratified train/test split?**
To guarantee the class ratio in train and test match the (already-balanced) full sample — standard practice, and cheap insurance against an unlucky split skewing evaluation on a task this close to 50/50 base rate.

**22. Why is the same random seed (42) used everywhere?**
So every model family — classical, RNN, DistilBERT — trains and evaluates on the *identical* split. That's what makes the comparison table meaningful: differences in the results are attributable to the model, not to accidentally different data.

---

## C. Classical ML

**23. Why TF-IDF instead of embeddings (Word2Vec/FastText) for the classical models?**
Faster to fit, trivially interpretable at the token level (which matters for LIME, Q52-55), and — per the DT/RF postmortem (Q29) — using from-scratch embeddings as classical-model input was plausibly implicated in one of the original bugs, so the rebuild's default pipeline deliberately doesn't lean on it without first re-validating the base pipeline.

**24. Walk me through the 8 classical models you compare.**
Logistic Regression, MultinomialNB (alpha-tuned), Decision Tree, Random Forest, LinearSVC, SGD-hinge-loss (a second linear-SVM formulation), XGBoost, LightGBM — plus a majority-class `DummyClassifier` baseline for every one of them to be compared against.

**25. Why no RBF-kernel SVC?**
Full-kernel SVC is O(n²)-O(n³) in training rows. At 160,000 training rows that's realistically hours to tens of hours, not a "slower but fine" trade-off — genuinely impractical at this scale. LinearSVC and hinge-loss SGD are the standard, practical linear-SVM substitutes, and both train in under a second here.

**26. What was wrong with the original MultinomialNB?**
Its Laplace smoothing parameter (`alpha`) was set to 1,500,000. At that scale, smoothing doesn't regularize the model, it erases the actual word-count statistics — the model degenerates toward predicting class priors regardless of input. Worse, the notebook's own `GridSearchCV` only searched `alpha` in `range(1_500_000, 2_000_000, 10_000)` — the "tuning" process structurally couldn't find a working value.

**27. How did you fix the MultinomialNB alpha issue?**
Re-grid-searched over a sane range, `[0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]`, scored on F1 via 5-fold CV. On the real 200k-row run, the best value found was 10.0 — the top of the searched range, which is worth flagging as a signal the search range could be widened further in future work, not a solved-and-done result.

**28. Why grid-search on F1 and not accuracy?**
The classes are balanced (~50/50) so accuracy isn't badly misleading here, but F1 is still the more informative choice when precision/recall trade-offs matter (moderation systems generally care asymmetrically about false negatives vs. false positives), and it's the same metric used to rank every other model in the results table — consistent scoring across the whole comparison.

**29. Why do Decision Tree and Random Forest perform so much worse than Logistic Regression, when the original coursework reported them "tied"?**
Root cause traced to the original notebook: its feature variable (`X_train`/`X_test`) was silently overwritten four times as the notebook progressed through feature-extraction experiments (TF-IDF → Word2Vec → Word2Vec+VADER → FastText), so by the time DT/RF actually trained, they were fit on FastText embeddings, not TF-IDF — despite the notebook structure implying otherwise. Their carried-over hyperparameters (fairly conservative `min_samples_split` values) were tuned against that denser embedding space. Applied unchanged to a real, correctly-isolated TF-IDF pipeline, those hyperparameters make the trees barely able to split at all, collapsing toward the majority class.

**30. Would retuning DT/RF's hyperparameters against the correct TF-IDF features fix this?**
Likely, at least partially — lower `min_samples_split` would let the trees actually use the sparse TF-IDF signal. Not done in this project because the primary goal at that stage was demonstrating the corrected, leak-free pipeline and explaining the original discrepancy, not re-optimizing every classical model to its ceiling — noted as a natural next step if classical performance needs to improve further.

**31. Why does Logistic Regression outperform the tree-based models here?**
Sparse, high-dimensional TF-IDF features (5,000 dimensions, mostly zero per document) are exactly where linear models tend to do well and where trees tend to do poorly without heavy tuning — trees split one feature at a time and struggle to build efficient decision boundaries across thousands of near-orthogonal sparse dimensions, whereas a linear model naturally weights all of them simultaneously.

**32. Why is precision consistently higher than recall across every classical model?**
The models are conservative — when they do predict "flagged," they're usually right (precision 0.69-0.78 across the board), but they miss a large share of actual flagged messages (recall as low as 0.01-0.39). This is consistent with a bag-of-words model only catching messages with clear lexical toxicity signal and missing the flagged messages that were removed for non-lexical reasons (spam, off-topic, policy) — see Q52.

**33. How would you improve classical-model recall specifically?**
Threshold tuning (lowering the decision boundary below 0.5 trades precision for recall, tunable to whatever the moderation use case's cost asymmetry demands), class-weighted loss, or the feature-engineering additions from the original planning notes (caps-lock ratio, repeated-character ratio, emoji/profanity-lexicon features) that add signal beyond pure lexical toxicity.

**34. What's stratified 5-fold cross-validation doing here, and why does it matter?**
Reports an F1 mean/std across 5 folds for every model, in addition to the single held-out test score — confirms the reported numbers aren't a lucky/unlucky split artifact. In this project, CV mean tracks the held-out score closely for every classical model, which is itself a useful "no overfitting surprises" check to be able to state confidently.

**35. Why report train time and predict time per model?**
Latency and training cost are real production considerations, not just accuracy — a table that only reports F1 hides that, e.g., XGBoost/LightGBM take noticeably longer to train and predict than Logistic Regression or SGD for a modest F1 gain (or, here, a worse one), which is exactly the kind of trade-off a resume project should be able to discuss with real numbers rather than hand-waving.

**36. XGBoost and LightGBM weren't in the original notebooks — why add them?**
Gradient boosting on sparse TF-IDF features reliably outperforms plain decision trees/random forests in practice, and they weren't in the original scope at all — adding them was part of extending the classical baseline into something closer to what a real practitioner would actually compare (Stage 2 in the project's build plan).

---

## D. RNN / deep learning

**37. Why was the RNN's validation accuracy exceeding its training accuracy in the original notebook, and how did you find the cause?**
Root-caused by tracing the data pipeline: the original notebook built its dataset by concatenating a flagged block then a nonflagged block, never shuffled it, then called `model.fit(..., validation_split=0.2)`. Keras' `validation_split` slices an *unshuffled tail* of the array as validation — with class-ordered data, that tail slice is compositionally different from (and here, apparently easier than) the training portion. It's a data-ordering artifact, not real generalization.

**38. How did you verify that explanation was actually correct, rather than just plausible?**
By fixing the shuffle and re-running: the RNN's behavior flipped from the impossible "val > train" pattern to textbook overfitting (train accuracy climbing to 88% while validation accuracy oscillates 49-65% and validation loss increases after epoch 3) — the fix produced the *expected*, independently-sane failure mode instead of just a different number, which is strong evidence the original diagnosis was right.

**39. What does "textbook overfitting" look like in your RNN's training history, concretely?**
Training accuracy climbs steadily to ~88% by epoch 6; validation accuracy oscillates between 49% and 65% without a clear trend; validation loss decreases through epoch 3 then *increases* for the remaining epochs while training loss keeps falling — the classic divergence signature of a model memorizing the training set.

**40. What other bugs did you find in the original RNN notebooks besides the shuffle issue?**
The same positional (not label-based) class split as the shuffle issue shares a root cause with (Q12); a fabricated-data cell that hand-typed accuracy/val_accuracy numbers into a plot after the real training `history` object was lost — the single most damaging thing to find in a repo, since it's not a modeling mistake, it's fabricated results data; and an architecture bug (Q41).

**41. What was the RNN architecture bug?**
All three stacked `SimpleRNN` layers had `return_sequences=True`, including the last one feeding directly into `Dense(1)`. A recurrent layer with `return_sequences=True` outputs a value per timestep, not a single pooled vector per sequence — feeding a full per-timestep sequence into a single-unit `Dense` layer for binary classification is architecturally wrong. Fixed by dropping the flag on only the final `SimpleRNN` layer, so it returns one pooled vector per sequence as the classifier head expects.

**42. Why 3 stacked SimpleRNN layers instead of LSTM/GRU?**
That's the original notebook's architecture choice, kept as-is for the "fixed baseline" version rather than substituted, since the point of this stage was correcting bugs in the existing design, not redesigning it. LSTM/GRU (which handle long-range dependencies and vanishing gradients better than vanilla RNN cells) is explicitly listed as a natural next step, not yet done.

**43. Why is `SimpleRNN` particularly prone to the return_sequences mistake?**
It isn't specific to `SimpleRNN` — the same bug is possible with LSTM/GRU too. It's a general Keras footgun: `return_sequences=True` is required on every layer *except the last* when stacking recurrent layers (so each earlier layer can feed the next timestep-by-timestep), and it's easy to leave it on the final layer by habit or copy-paste.

**44. What's the Keras 3 migration issue you ran into, and how did you resolve it?**
`keras.preprocessing.text.Tokenizer` and `keras.utils.pad_sequences` — exactly what the original notebooks used — were removed outright in Keras 3, which is what Kaggle's TensorFlow image ships. Not renamed or deprecated, gone. Rewrote the tokenize/pad step using `tf.keras.layers.TextVectorization`, the modern native replacement: adapt on train text only, freeze the vocabulary, apply a fixed `output_sequence_length` for consistent tensor shapes across train and test.

**45. What's the RNN vocabulary gap you mentioned, and why does it matter for deployment?**
The `TextVectorization` layer that turns raw text into integers was built *outside* the saved Keras `Sequential` model, so the saved `model.keras` file (confirmed by inspecting its internal `config.json`) only contains `Embedding → SimpleRNN×3 → Dense` — no vocabulary. Without the exact word→index mapping the model was trained on, there's no way to correctly vectorize new text; using a differently-built vectorizer would silently produce wrong predictions. The deployment code detects this and raises a clear, actionable error rather than guessing.

**46. Why not just retrain the RNN locally to fix that instead of relying on Kaggle?**
TensorFlow is deliberately not installed in the local dev environment — training was always meant to run on Kaggle (§17 of the developer guide), and the fix (saving the vocabulary) is one cell already written in the Kaggle notebook; it just needs to be re-run.

**47. How does the RNN's real F1 (0.585) compare to the classical and transformer results, and does that ranking make sense?**
Sits exactly between Logistic Regression (0.507) and DistilBERT (0.621) — matching the expected capacity ordering (linear model < recurrent net < pretrained transformer). That the real numbers land in the theoretically expected order, after all three were independently trained on the same data/split, is itself a small sanity check that the overall pipeline is sound.

**48. Would you use this RNN in production over DistilBERT?**
No — DistilBERT is both more accurate (F1 0.621 vs 0.585) and, per its measured Kaggle training time, not meaningfully slower to train at this data scale. The RNN's main comparative value here is pedagogical/narrative (showing the classical→deep-learning→transformer capacity ladder with real numbers), not a production recommendation.

---

## E. Transformers / DistilBERT

**49. Why DistilBERT over BERT?**
DistilBERT is ~40% smaller and roughly 60% faster to fine-tune than full BERT, with a well-documented, modest accuracy trade-off. That trade-off matters directly here: it means more iterations fit inside Kaggle's free GPU quota, which is a real constraint for this project, not a hypothetical one.

**50. Why not RoBERTa or DeBERTa, which generally outperform BERT/DistilBERT?**
Explicitly scoped as future work, not this stage — the goal for the MVP was one solid transformer result to complete the classical→RNN→transformer ladder, not exhaustively sweeping transformer variants. RoBERTa/DeBERTa comparison is a natural, already-identified next step.

**51. Why `max_length=64` for tokenization?**
Chat messages are short — nowhere near BERT's usual 128-512 token budget — so 64 comfortably covers real message lengths without wasting compute padding every sequence to an unnecessarily long fixed length.

**52. Why does DistilBERT top out at ~68% accuracy instead of the 85%+ that was originally hoped for?**
Traced via LIME (run on the classical model, but the finding generalizes): a real share of "flagged" messages aren't toxic language at all — spam, off-topic content, and policy-based removals with no lexical toxicity signal, e.g. `"Te quiero mucho Hina ❤❤"` was flagged despite being an affectionate, non-toxic message. "Flagged" means *any* moderator action, not toxicity specifically. That's a structural ceiling from the label definition itself — no model reading only the message text, however capable, can fully close that gap.

**53. Why doesn't DistilBERT use the same preprocessing pipeline as the classical models?**
Its subword tokenizer was pretrained on natural, cased, unstemmed text. Feeding it stemmed root-forms (e.g. "running" → "run") destroys information its vocabulary was built to exploit and measurably hurts fine-tuning quality — this is a deliberate, documented branch in the pipeline, not an inconsistency.

**54. How did you make the same fine-tuning script run identically on your laptop and on Kaggle?**
By not writing any device-selection logic at all — HuggingFace's `Trainer`/`TrainingArguments` inspects `torch.cuda.is_available()`/MPS availability itself. Confirmed empirically, not just assumed: the identical script printed `Training device: mps` locally and `Training device: cuda:0 | GPUs: 2` on Kaggle, with zero code differences between the runs.

**55. How do you know both Kaggle GPUs were actually being used, not just one?**
From the step count: 160,000 training rows ÷ (batch size 64 × 2 GPUs, effective global batch 128) = 1,250 steps/epoch × 3 epochs = 3,750 total steps — which is exactly what the run reported. If only one GPU were active, the effective batch would've been 64 and the step count would have been double that.

**56. Why `fp16=torch.cuda.is_available()` instead of always using fp16?**
T4 GPUs have tensor cores that give a real speedup on mixed-precision (fp16) matrix operations; Apple Silicon's MPS backend doesn't get the same benefit from fp16 the way CUDA does. Making it conditional on CUDA availability means the same script picks up the free speedup on Kaggle without needing a separate "Kaggle version" of the code.

**57. What was the actual measured DistilBERT training time, at what scale?**
1,000 rows (smoke test): 40.7 seconds total, locally on M1 MPS. 200,000 rows (the real run used for the reported results): approximately 19-20 minutes on Kaggle, T4×2, fp16 — derived from the observed training rate of 3.21 iterations/second across 3,750 total steps.

**58. Why is recall the main driver of DistilBERT's improvement over classical models, not precision?**
DistilBERT's recall (0.531) is meaningfully higher than Logistic Regression's (0.390), while precision is comparable (0.749 vs 0.726) — meaning the transformer is finding more of the actually-flagged messages, not just being more confident on the easy cases the classical model already caught. That's the more valuable kind of improvement for a moderation use case, where missed flagged content (false negatives) is usually the costlier failure mode.

**59. What would you try next to push DistilBERT's F1 higher?**
Given the LIME finding (Q52), the highest-leverage next step probably isn't a bigger/different transformer at all — it's richer input features that capture non-lexical signal (message metadata, posting frequency/burst patterns, account history) since the ceiling appears to be about what's *available* in the text, not the model's capacity to read it.

**60. Would you fine-tune on the full 7.7M rows if you had unlimited compute?**
Diminishing returns are likely well before that scale for a binary classification task at this feature complexity — the more valuable use of additional compute would be a data-scaling ablation (train at several sizes: 10k, 50k, 150k, 400k, plot the F1 curve) to actually show where returns flatten, rather than assuming full-dataset training is automatically better.

---

## F. Explainability

**61. Why LIME instead of SHAP?**
SHAP's model-agnostic explainers (Kernel/Permutation) are computationally expensive, and that cost scales further on high-dimensional sparse features like a 5,000-dim TF-IDF vector. LIME's local surrogate-model approach is materially cheaper for the same job on this feature type, and its per-instance "which tokens pushed this prediction" framing is exactly what's needed to explain an individual classical-model prediction.

**62. How does LIME actually work, mechanically?**
It perturbs the input (here, by removing/including different subsets of tokens from the message), gets the model's prediction on each perturbation, then fits a simple local model (typically linear) around the original prediction, weighted by how similar each perturbation is to the original input. The fitted local model's coefficients become the token-level "contribution" scores — it's explaining the model's local decision boundary around one specific input, not the model globally.

**63. What does `build_predict_fn` actually pass to LIME, and why does that matter?**
A closure that runs each of LIME's perturbed texts through the *exact same* `preprocess_text()` → `vectorizer.transform()` path used at real inference time, then returns `model.predict_proba()`. This matters because LIME perturbs raw text, and if the function it calls doesn't apply the same preprocessing the model was actually trained on, the "explanation" would be explaining a different function than the one actually deployed.

**64. What's the actual finding LIME surfaced in this project?**
That several real, randomly-sampled "flagged" messages aren't toxic language at all — e.g. an affectionate Spanish-language message, a non-hostile phrase about "kissing the floor." This showed that "flagged" in the dataset means any moderator action (deletion/hiding), not toxicity specifically, which explains the accuracy ceiling across every model, not just the classical ones (Q52).

**65. Could LIME's explanation itself be misleading — how would you sanity-check it?**
Yes, in principle — local surrogate models are approximations, and can behave oddly with a small perturbation-sample count or highly nonlinear local decision boundaries. Sanity check used here: cross-referencing LIME's "not toxic" verdict against the actual message text by eye, rather than trusting the tool blindly — the finding held up on manual inspection, not just LIME's own output.

**66. Would LIME work the same way on DistilBERT?**
Yes — LIME is model-agnostic, so `build_predict_fn`'s pattern (perturb text, get probabilities, fit local surrogate) generalizes to any model exposing a `predict_proba`-shaped function, transformer or not. Not yet implemented for DistilBERT in this project; SHAP's attention-aware explainers were flagged as the better-fit tool specifically for the transformer (Q61), as future work.

**67. How would explainability change your moderation product decisions?**
It reframes the problem: if a chunk of the accuracy ceiling comes from non-lexical flagged content (spam, off-topic, policy violations), the fix isn't "train a bigger language model," it's adding non-lexical signal (rate-limiting/burst detection for spam, account metadata for policy violations) — a genuinely different engineering direction than pure NLP model improvement.

---

## G. Deployment & MLOps

**68. Describe the deployment architecture.**
Two surfaces sharing the same model-loading/prediction code: a FastAPI service (`/health`, `/models`, `/predict`) and a Streamlit UI that either calls that API or predicts in-process directly, switched by an `API_URL` environment variable. A multi-model registry loads all three trained model families (classical/RNN/DistilBERT) independently at startup.

**69. Why design it so one model failing to load doesn't take the whole service down?**
Because the three models have genuinely different, independent failure modes — a missing file, a missing dependency (e.g. TensorFlow not installed), a missing auxiliary artifact (the RNN's vocabulary, Q45) — and none of those should mean "the service is down," only "that one model isn't available right now." `GET /models` reports exactly what's available and why the rest aren't, rather than the service just crashing on the first broken loader.

**70. Walk me through what happens when a `/predict` request comes in with no model specified.**
The API walks `DEFAULT_ORDER = ["distilbert", "rnn", "classical"]` and serves the first one that's actually loaded and available — i.e., the best-performing model that's currently servable, with automatic degradation to a weaker-but-available model rather than failing outright.

**71. Why is the model-loading code split into three lazy-import functions instead of one module with all three imports at the top?**
`model_io.py` is imported by both `main.py` (which only ever needs the classical/joblib path) and the deployment code. A top-level `import tensorflow` would force every classical-only run to have TensorFlow installed for no reason it actually needs. Each heavy dependency (`transformers`, `tensorflow`) is imported inside its own loader function instead, so only the code path that actually needs it pays the import cost.

**72. Why joblib for the classical model instead of pickling directly?**
`joblib` is scikit-learn's own recommended serialization approach — it handles the numpy arrays embedded inside fitted estimators (e.g. `TfidfVectorizer`'s vocabulary, `LogisticRegression`'s coefficients) more efficiently than raw `pickle`.

**73. How does the Streamlit app avoid reloading the model on every button click?**
`@st.cache_resource` on the model-loading function — Streamlit reruns the entire script top-to-bottom on every widget interaction by default, so without that cache decorator, every click would reload the model weights from disk, which is unnecessary latency for weights that don't change between requests.

**74. Why FastAPI over Flask?**
Async-native, automatic request/response validation via Pydantic models (`PredictRequest`/`PredictResponse` here), and free interactive API docs generated from those type annotations — a good fit for a small, strictly-typed prediction service where "does this request even have the right shape" is worth catching before it reaches model code.

**75. How do you score model confidence for models that don't have `predict_proba` (LinearSVC, SGD)?**
Fall back to `decision_function()`'s raw margin, passed through a sigmoid to squash it into `[0, 1]` — explicitly documented in code as an *approximation*, not a calibrated probability, since presenting it as a true probability without that caveat would be a real, easy-to-miss correctness bug for anyone building on top of this API later.

**76. What's the single most important thing you'd change before this went to real production?**
Load/stress testing — the API has never been benchmarked under concurrent load, only manually tested for correctness. "How would this scale to 10M predictions" (Q98) is currently answered from first principles, not from a benchmark against this specific service, and that gap should close before any real scale claim.

**77. What deployment bug did you find and fix that wasn't about model correctness at all?**
NLTK's corpus downloads (`ensure_nltk_data()`) were lazy — triggered on the *first* real prediction request. In a fresh container, that means the very first classical-model API call would block on a network call to NLTK's servers before it could respond, with no guarantee the deploy platform allows that egress at request time. Fixed two ways for two different deploy paths: baked into the Docker image at *build* time for the Render/Docker path, and called eagerly at Streamlit app *startup* (not first click) for the HF Spaces path.

**78. Why does that fix differ between the Docker path and the Streamlit-Spaces path?**
Because they're genuinely different execution contexts: Docker/Render builds an image ahead of time, so a `RUN` step at build time bakes the data in permanently. A native HF Streamlit Space doesn't use that Dockerfile at all — it just runs the Python script directly — so the equivalent fix there is making sure the download happens during the app's own startup sequence (which the platform already expects to take a little time) instead of during a user's first interaction.

**79. Why HF Spaces over Render, or vice versa?**
HF Spaces' free CPU-basic tier needs no separate hosting account setup beyond HF itself and no GitHub-repo prerequisite (can push directly to the Space's own git remote or drag-and-drop files) — lower friction for a single in-process Streamlit app, which is exactly this project's default deploy shape. Render is a reasonable alternative specifically if you want the two-service (separate FastAPI backend + frontend) architecture story for an interview, but needs a GitHub-connected repo as a prerequisite.

**80. Why keep the requirements.txt for the HF Space deploy separate/trimmed from the main project's requirements.txt?**
The Space, in its first deployed version, only serves the classical model — it has no need for `torch`, `transformers`, `xgboost`, `lightgbm`, `gensim`, or several other training-time-only dependencies the main project's `requirements.txt` carries for `main.py`. A trimmed requirements file for the Space keeps the container build fast and small instead of pulling multi-gigabyte packages (`torch` especially) that would sit completely unused.

**81. What would deploying DistilBERT to the live Space require, beyond just adding the model?**
Git LFS — `model.safetensors` is roughly 270MB, well over GitHub/HF's 10MB plain-git file-size threshold, so it needs to be tracked via `git lfs track` before it can be committed at all.

**82. How would you monitor this in production?**
Structured request/response logging (input length, model used, prediction, confidence, latency) at minimum; ideally paired with periodic re-evaluation against a held-out labeled sample to catch data/model drift over time, since chat/moderation norms shift.

**83. What's your rollback strategy if a newly deployed model performs worse in production than expected?**
Because the registry pattern (Q69-70) already treats each model as independently loadable/servable, rolling back is as simple as pointing `DEFAULT_ORDER`/the model artifact back at the previous version's file — no code redeploy needed, just a model-artifact swap.

---

## H. The bug-fixing story (a genuinely strong interview thread)

**84. Summarize, in order, every real bug you found in the original project.**
(1) MultinomialNB `alpha=1,500,000`, with a grid search that only ever searched an equally-broken range. (2) TF-IDF fit on the full dataset before the train/test split (mild leakage). (3) A positional (not label-based) class split in the RNN notebooks. (4) Unshuffled, class-ordered data feeding Keras' `validation_split`, producing an impossible val>train accuracy result. (5) A fabricated-data cell hand-typing accuracy numbers into a results plot. (6) An RNN architecture bug (`return_sequences=True` on the final recurrent layer). (7) A silently-overwritten feature matrix in the DT/RF notebook, meaning those models trained on FastText embeddings, not TF-IDF, despite appearances.

**85. Which of those bugs would you consider most serious, and why?**
The fabricated accuracy-values cell — everything else is a methodology mistake that produces a *wrong but honestly-arrived-at* number; that one is literally invented data presented as a real result, which is a different and more serious category of problem in any technical work.

**86. How did you find the MNB alpha bug specifically?**
Reading the actual notebook code (not just the reported summary) — the `GridSearchCV` param grid was `range(1_500_000, 2_000_000, 10_000)`. Seeing that range immediately explains why "tuning" never fixed the underlying problem: the search space itself was already broken.

**87. How did you find the DT/RF feature-overwrite bug?**
By converting the original notebook to a script (`jupyter nbconvert --to script`) and reading the code top-to-bottom in execution order, rather than trusting the notebook's visual cell structure — the notebook's `X_train`/`X_test` variable got reassigned by four separate feature-extraction blocks in sequence, and only the *last* assignment (FastText) was actually in scope when DT/RF trained, even though the notebook's layout made it look like they were trained on TF-IDF.

**88. How did you verify the RNN shuffle-bug diagnosis rather than just asserting it?**
By fixing it and observing that the symptom changed to the expected, sane failure mode (overfitting) instead of persisting or changing randomly — see Q38. A diagnosis that predicts a specific, verifiable outcome and then produces exactly that outcome is much stronger evidence than a plausible-sounding explanation alone.

**89. If you hadn't had time to fix every bug, which would you have prioritized?**
The fabricated-data cell, unconditionally — it's the one thing that actively damages credibility if a reviewer opens the repo, independent of whether the modeling itself is otherwise sound. The alpha bug and the RNN issues affect specific numbers; the fabricated cell affects trust in the whole project.

**90. What process would you put in place to prevent bugs like these in future notebook-driven work?**
Convert exploratory notebook work into a proper `src/` package with functions under version control as soon as a pipeline stabilizes, rather than continuing to iterate by rerunning cells in place — cell-order and variable-reuse bugs (Q29, Q39) are specifically notebook-shaped failure modes that a script/module structure with explicit function boundaries makes much harder to introduce silently.

**91. Did fixing these bugs always make the numbers better?**
No, and that's important — fixing DT/RF's feature pipeline made their reported performance *worse* (collapsing toward majority-class), not better, because the original "good" numbers were measuring the wrong thing. Good bug-fixing isn't optimizing for numbers to go up; it's making the numbers actually mean what they claim to mean.

---

## I. General ML / production / scaling

**92. How would you deploy this at scale (e.g. real-time moderation on a live platform)?**
Classical/RNN inference is cheap enough to run synchronously in the request path even at high volume. DistilBERT inference is the one piece worth batching — queue incoming messages briefly and batch-predict, or run it async and only synchronously gate on the cheaper classical model, escalating to the transformer for borderline/uncertain cases (a two-stage cascade).

**93. Why not just use GPT-4 (or another frontier LLM) for this instead of training anything?**
It's a legitimate baseline to compare against (the project's own planning notes scope exactly this as an optional zero-shot comparison row) — but for a high-volume, low-latency, cost-sensitive production use case like live chat moderation, a fine-tuned small model like DistilBERT is very likely both cheaper and faster per prediction at scale than a hosted frontier-LLM API call, for a task that doesn't need general reasoning — it needs one well-scoped binary decision.

**94. How would you support multilingual chat, given the current pipeline is English-centric (NLTK stopwords, stemming)?**
The classical pipeline's stopword/stemming step is genuinely English-specific and wouldn't transfer directly. DistilBERT's approach is more portable in principle — a multilingual base checkpoint (e.g. `distilbert-base-multilingual-cased`) with minimal-to-no classical-style preprocessing (consistent with this project's own finding that heavy normalization hurts subword-tokenizer models, Q16) would be the more natural extension point.

**95. How would you support incremental/online training as new moderation decisions come in?**
Classical linear models (`SGDClassifier` is already in the comparison, not by coincidence) support true incremental `partial_fit` updates cheaply. DistilBERT would more realistically be periodically re-fine-tuned on a rolling recent-data window rather than updated per-example, given the cost of a fine-tuning run versus the cost of a single gradient step.

**96. What's your plan for concept drift — moderation norms and slang change over time?**
Periodic re-evaluation against a fresh, recently-labeled sample (not just trusting a static test set indefinitely), with a defined trigger (e.g. a measured accuracy drop on recent data) for when to retrain rather than retraining on a fixed calendar schedule regardless of whether drift has actually happened.

**97. How would you reduce inference latency further if it became a bottleneck?**
For DistilBERT specifically: distillation is already the whole point of choosing it over BERT, but further options include ONNX export/quantization for CPU inference, or dropping to the classical model as the default path with DistilBERT reserved for a smaller escalation subset (the cascade idea from Q92).

**98. How would this scale to 10 million predictions (per day / per batch)?**
Depends heavily on real-time vs. batch: for a batch job, this is embarrassingly parallel — shard the input and run classical/RNN/DistilBERT inference across as many workers as budget allows, since each prediction is independent. For real-time, the cascade approach (Q92) plus horizontal scaling of stateless API replicas behind a load balancer is the standard shape; the current deployment's registry design (each model loaded once at process startup, not per-request) already supports that kind of horizontal replication without changes.

**99. What testing exists for this project, and what's missing?**
Every model was verified by actually running it and inspecting real output at each stage (smoke tests on synthetic data before committing to real runs, manual API testing with real messages) — but there's no automated test suite (pytest, CI) checking these things stay correct as the code changes. That's an honest, named gap, not something to claim is covered.

**100. How would you set up CI/CD for this project?**
Unit tests around the pure-logic pieces (label encoding, the balanced-sampling function's class-purity guarantee, the vectorizer train/test-only-fit behavior), a smoke test that runs the full classical pipeline on a tiny synthetic dataset (similar to what was done manually during development) on every PR, and a separate, manually-triggered or scheduled job for the expensive GPU-bound training runs rather than running those on every commit.

**101. What's the biggest limitation of this project as it stands?**
The accuracy ceiling traced to the dataset's label semantics (Q52) — "flagged" conflates toxicity with spam/off-topic/policy removals, and no amount of better modeling on message text alone fixes that. The honest fix is a better-labeled dataset or additional non-text features, not a bigger model.

**102. If a company asked you to build this feature from scratch (not as a portfolio project), what would you do differently on day one?**
Start with the label-semantics question (what exactly does "flagged" mean, and should it be split into sub-categories) before touching any model — the single biggest ceiling on this project (Q52, Q101) is a data-definition problem discovered late, and in a real product setting that conversation should happen before any modeling work, not after.

---

## J. Behavioral / soft questions tied to this project

**103. Tell me about a time you found a critical bug in existing work.**
Reading the original coursework's MultinomialNB grid search and realizing the search range itself (`1.5M-2M`) was the actual problem, not a bad random search outcome — see Q26, Q86. Good answer shape: describe *how* you noticed (reading actual code, not trusting a summary), what you did about it, and what you verified afterward.

**104. Tell me about a time you had to fix someone else's (or your past self's) mistake without being defensive about it.**
This whole project is built on finding and fixing a 3-person team's coursework bugs, including your own past decisions. Emphasize: the goal was making the numbers *trustworthy*, not making them look good — and several fixes made results worse, which was the correct outcome (Q91).

**105. Describe a technical decision you made under a real constraint (time, compute, budget).**
Choosing DistilBERT over BERT specifically because of Kaggle's free-GPU-quota constraint (Q49) — a concrete, real trade-off with a measurable justification (size/speed vs. accuracy), not an arbitrary choice.

**106. Tell me about a time you had to learn a new tool or API quickly.**
The mid-project Keras 3 migration (Q44) — `Tokenizer`/`pad_sequences` were removed with no warning between when the original notebooks were written and when this project ran on Kaggle's current image; required diagnosing the exact failure, understanding why the replacement (`TextVectorization`) works differently, and rewriting the affected pipeline correctly, under real time pressure mid-build.

**107. How do you decide when a project is "done enough" to ship versus needing more polish?**
The MVP-first structure of this project is itself the answer: classical baselines, one transformer, LIME, and a deployable API were treated as the complete, shippable core; a documented list of scoped-but-deferred future work (SHAP on the transformer, LLM zero-shot baseline, live public deploy, RNN production-readiness) exists precisely so "done for now" doesn't mean "no further ideas," just "the current scope is complete and honestly labeled as such."

**108. How do you handle disagreeing with a tool's or a collaborator's suggested approach?**
When advice for this project's deployment (switching from HF Spaces to Render because "HF now requires a paid plan") turned out to rest on a factually incorrect premise, the right move was verifying the specific claim (a quick, current web search) rather than either blindly following or blindly dismissing the suggestion — the surrounding advice (check path portability, check for missing dependencies) was still good and worth acting on independently of the wrong premise.

**109. What's a time you had to say "I don't know, let me check" instead of guessing?**
Whether HF Spaces' free tier still existed before recommending a deployment path (Q108) — rather than relying on stale or assumed knowledge for a claim that directly affected a real decision, it was worth an explicit verification step before answering.

**110. What are you most proud of in this project?**
Not any single model's accuracy number — the bug-finding-and-fixing narrative (section H), because it demonstrates the actual skill that transfers to any real job: the ability to read someone's (or your own) work skeptically, find where the numbers don't actually mean what they claim to, and fix it in a way you can independently verify rather than just assert.

**111. What would you tell a teammate who wants to skip writing tests/verification "because it's just a small script"?**
This project is a direct counterexample — the original "small" preprocessing/training notebooks had bugs that survived an entire course submission and a written paper citing the (wrong) results as benchmarks. Scale of the script has nothing to do with whether an untested assumption in it can silently produce wrong numbers.

**112. How do you prioritize when there's more good work to do than time to do it?**
The Tier-based roadmap this project used (Tier 0: fix what's broken regardless of anything else, then progressively more ambitious tiers) — fix correctness issues first unconditionally, since they undermine everything built on top of them, then layer in scope by expected resume/interview value versus cost, treating "optional" items (Q59 LLM baseline) as genuinely optional rather than silently letting scope creep block shipping the core.

---

## K. Logical fallacy detection extension

**113. What does the fallacy module add, and why extend the project in this direction?**
13-way classification of logical fallacies (ad hominem, circular reasoning, false causality, etc.) on Jin et al.'s LOGIC dataset. Chosen over other candidate extensions (political-stance detection, a "nuance score") because it's a genuinely harder ML problem — multi-class, small, imbalanced — with a well-defined published baseline to compare against, rather than an open-ended, hard-to-defend classification like "bias."

**114. Why is this single-label, and does that match the paper's own framing?**
Confirmed directly from the raw CSVs before writing any code: each example has exactly one `updated_label`. The paper's own text describes the task as "multi-label classification," which sounds like a contradiction — resolved by noting their architecture is NLI-style, matching each candidate label as an independent yes/no decision against the premise, which supports a multi-label-shaped evaluation even when the ground truth is single-label. Worth being able to explain this discrepancy rather than just repeating the paper's framing uncritically.

**115. Why LOGIC over other fallacy/argument datasets (Argotario, MAFALDA)?**
Smallest, cleanest, with an official train/dev/test split from the paper itself — the fastest path to a working, comparable baseline. MAFALDA (which aggregates multiple sources with span-level annotations) is a reasonable v2 direction, not attempted here — scoped out deliberately rather than attempted and abandoned.

**116. Why macro-F1 and not accuracy or micro-F1 as the primary metric?**
The 13 classes are meaningfully imbalanced (39 `equivocation` examples vs. 319 `faulty generalization`). Macro-F1 weights every class equally regardless of frequency, so the model's real (poor) performance on rare classes can't hide behind good performance on common ones — the same principle behind using F1 over accuracy in the toxicity module, applied to a harder, more imbalanced label space.

**117. Walk me through the out-of-domain evaluation and what it showed.**
The LOGIC-trained model evaluated directly on LogicClimate (climate-news claims, a different register and domain) without any fine-tuning on it: accuracy collapses from 57.7% to 14.7%, F1-macro from 49.5% to 12.2%. Matches the published paper's own finding of severe degradation under the same domain shift — their models drop from ~53-59% to ~23-27% F1. Confirms the OOD-collapse pattern isn't specific to this project's simplified setup.

**118. What's calibration, and why did you check it separately from accuracy?**
Whether a model's confidence matches its actual correctness rate — a well-calibrated model that's 80% confident is right about 80% of the time. Checked via Expected Calibration Error (binned confidence-vs-accuracy gap). The OOD result showed calibration degrading even more sharply than accuracy (ECE 0.058→0.264) — meaning the model isn't just wrong more often out-of-domain, it's wrong *while still reporting high confidence*, which is a more dangerous failure mode for a deployed system than "wrong but uncertain," since a confidently-wrong model can't be distinguished from a confidently-right one without checking calibration specifically.

**119. What's the "structure vs. content" hypothesis this whole extension investigates?**
Whether fallacy detection depends on an argument's logical structure (quantifiers, connectives, repeated-term patterns) or its topic (specific nouns/entities). If a model has genuinely learned fallacy structure, it should still classify correctly when the topic is stripped away or swapped for an unrelated one; if it's relying on topic/vocabulary shortcuts, stripping or swapping the topic should degrade it.

**120. Why isn't "strip out nouns and adjectives" the same as "isolate logical structure"?**
Because natural language isn't pre-formalized into logical form — extracting genuine argument structure from raw text is itself a hard, unsolved NLP problem, not a simple POS-tag filter. Naive content-word masking is an approximation, and a demonstrably lossy one here: it also strips single-occurrence words that carry real signal (e.g. sentiment-bearing adjectives relevant to *appeal to emotion*), not just "topic" in the narrow sense. The gap between "mask nouns" and "isolate structure" is exactly what Phase 4's negative result traces back to.

**121. Describe the structure distillation approach and how it differs from the paper's.**
spaCy NER + POS tagging identifies content words (entities, proper nouns, common nouns, adjectives, numbers); repeated mentions of the same word (matched by lemma) get the same `[MSKn]` token, distinct words get distinct IDs. The paper's version uses CoreNLP coreference resolution + Sentence-BERT paraphrase-span similarity to identify only *coreferent* spans for masking, leaving single-mention content words untouched. This project's simplified version masks every content word uniformly — a deliberate, documented trade-off (lighter pipeline, no CoreNLP/SBERT dependency) with a real accuracy cost, not an unnoticed limitation.

**122. Tell me about a bug you found in this part of the project.**
The first structure-aware training run showed it losing to baseline — before accepting that as a finding, checked the actual tokenization: `[MSK1]` wasn't a registered vocabulary token, so it was shattering into 5 meaningless WordPiece fragments (`'[', 'ms', '##k', '##1', ']'`) with no learned meaning, and different mask IDs became indistinguishable noise after subword splitting. The masking wasn't isolating structure, it was destroying information. Fixed via `tokenizer.add_tokens()` + `model.resize_token_embeddings()`, registering each placeholder as one real, learnable token — verified directly by re-tokenizing and confirming `[MSK1]` now tokenizes as a single unit.

**123. How did you verify the mask-token fix actually worked, rather than assuming it did?**
Re-ran the exact tokenization check before and after: `['[', 'ms', '##k', '##1', ']', ...]` before, `['[msk1]', 'is', 'a', ...]` after — a directly observable, unambiguous confirmation, not an inference from downstream metrics alone (which is important, since the downstream metrics *still* showed structure-aware losing after the fix — if verification had relied only on "did the numbers get better," that would have looked like the fix failed, when actually it fixed a real bug and simply didn't flip the underlying (separate, legitimate) negative result).

**124. After fixing the tokenization bug, structure-aware still underperformed baseline. What did you do?**
Didn't stop at "the hypothesis is wrong" or force a positive spin — investigated further with two more independent methods (unsupervised clustering, paraphrase-invariance robustness), both run without knowing in advance which way they'd point. That's the right response to an unexpected result: get more independent evidence before concluding anything, not more attempts to make the first number look better.

**125. What is a paired bootstrap, and why did you use one here?**
Resample the 300-example test set with replacement many times (1,000 here); for each resample, compute both models' metric and record the delta; the 95% CI is the 2.5th/97.5th percentile of that delta distribution. Used because a single point-estimate delta from 300 examples doesn't convey how much that number could move under a different random test sample — the CI on this project's delta ([-7.8%, +3.7%]) crosses zero, meaning the -3 point gap, while consistent in direction across seeds, isn't statistically airtight at this sample size.

**126. If the confidence interval crosses zero, doesn't that mean the result doesn't mean anything?**
No — it means the *magnitude* shouldn't be overclaimed as definitively established, not that the *direction* is meaningless. All 3 seeds and 76% of bootstrap resamples favor baseline; that consistency is real signal even though the interval can't rule out zero at 95% confidence. The honest reporting is "consistent direction, not yet statistically conclusive," which is a meaningfully different (and more defensible) claim than either "proven" or "meaningless."

**127. Is a dataset this small (2,449 examples) even big enough to draw conclusions from?**
Big enough for a legitimate signal, not big enough to trust a single run's point estimate — which is exactly why the project adds statistical rigor (multi-seed training, bootstrap CI) rather than either avoiding small-N problems or reporting numbers with false precision. Worth noting: the published paper this work is grounded in used the same dataset at the same scale and got through peer review at a real venue — small-N is the norm for this specific task (expert fallacy labeling is expensive), not a flaw unique to this project.

**128. Explain the unsupervised clustering check and what it showed.**
K-means (k=13) on mean-pooled DistilBERT embeddings — once for raw text, once for structure-distilled text — scored against true fallacy labels via normalized mutual information, without the clustering algorithm ever seeing the labels itself. Raw text scored slightly higher (NMI 0.172 vs. 0.144) — both weak in absolute terms, but the direction agrees with the supervised result: this project's masking loses more than it isolates.

**129. Why check for a topic-fallacy confound, and what did you find?**
If certain topics correlate strongly with certain fallacy types in a small dataset, a classifier could be learning a topic shortcut that wouldn't generalize, rather than real fallacy structure — worth knowing regardless of which way it points. Found a statistically significant association (chi-square, p<0.0001) — but inspecting the actual LDA topic word lists showed several topics capturing the dataset's quiz-question *phrasing format* (words like "fallacy," "example," "logical" clustering together), not genuine subject matter, since LOGIC is sourced from trivia/education sites. Reported as a dataset-specific artifact, not a generic claim about fallacious arguments.

**130. Describe the paraphrase-invariance test and why you built a rule-based paraphraser instead of using an LLM.**
Generates paraphrases that swap only content words (via WordNet synonyms / small entity-substitution pools) while leaving connectives, quantifiers, negation, and verbs untouched — reusing the exact same content/structure split as the masking approach, so the paraphrase can't accidentally change whether the fallacy is actually present. An unconstrained LLM paraphraser risks exactly that: if it "improves" the fallacious structure while paraphrasing, a prediction flip would reflect a genuinely different input, not model brittleness. Rule-based also means free and reproducible — a deliberate project-wide choice to keep this extension free of any external API dependency.

**131. What bugs did you find building the paraphrase generator?**
Two. First, pooling WordNet synonyms across all senses of a word picked up unrelated meanings (`good`→`ripe`, `bad`→`regretful`, `better`→`expert`) — fixed by restricting to the first, most-frequent sense only. Second, spaCy's NER doesn't always tag every mention of the same entity consistently within one document (e.g. "Hummers" caught as PERSON the first time, missed the second time in the same sentence), which broke the repeated-term structure that matters most for circular-reasoning cases — fixed with a second pass applying the same substitution to any exact text match, regardless of whether NER caught that specific occurrence.

**132. What was the actual result of the paraphrase-invariance test?**
Baseline's prediction flip rate under paraphrase: 13.7% (41/300). Structure-aware's: 2.3% (7/300) — roughly 6x more stable. This is the strongest, most interpretable finding across the whole investigation.

**133. Isn't the structure-aware model's low flip rate a bit of a trivial result, given its input already strips the words being swapped?**
Partly, yes, and worth saying so unprompted rather than waiting to be caught on it — the structure-aware model's near-invariance is partly definitional, since paraphrasing swaps content words that get masked away regardless of their specific identity. The genuinely informative number is the *baseline's* 13.7% — real, measured evidence that a plain fine-tuned model is meaningfully sensitive to wording changes that shouldn't matter for the underlying fallacy classification.

**134. Give a concrete example from the paraphrase-invariance test.**
An argument structured as a syllogism about a national group's stated preference — swapping the mentioned nationality (e.g. "French" → "Canadians") while keeping the exact logical form identical flips the baseline model's predicted fallacy type. Same reasoning pattern, different demographic mentioned, different answer — a reproducible demonstration that the baseline is keying on surface content, not argument structure, for at least some fraction of its predictions.

**135. Overall, across Phases 4, 4.5, and 5 — did the structure-vs-content hypothesis hold up or not?**
Both, in different ways, and that nuance is the actual finding: the hypothesis didn't hold on accuracy (structure-aware underperforms, Phases 4 and 4.5 agree) but did hold on robustness (structure-aware is far more paraphrase-stable, Phase 5). The honest synthesis is that this project's simplified masking trades accuracy for robustness — it loses real signal by masking too aggressively, but it does succeed at the one thing it was actually designed to test.

**136. If the "flagship" result came out negative on accuracy, why present it as a positive part of the project rather than a failure?**
Because the alternative — a suspiciously clean, uncomplicated positive replication of a published result — would be a weaker, less examined story under real questioning. This result required catching and fixing a real bug, running a proper statistical test instead of trusting a point estimate, and gathering two more independent lines of evidence before drawing any conclusion. That process is the actual transferable skill; the specific sign of the delta is much less important than whether the investigation of it was rigorous.

**137. What would a more faithful replication of the paper's method need, beyond what you built?**
Two things this project's version deliberately doesn't include: real coreference resolution (CoreNLP or similar) instead of lemma-matching, so single-mention content words stay untouched and only genuinely coreferent spans get masked; and the paper's NLI-style architecture — matching a structure-aware premise against a structure-aware *hypothesis* (a logical-form template per fallacy class) — rather than feeding masked text into a standard classification head. Both are plausible, specifically-named contributors to the accuracy gap, not vague future-work hand-waving.

**138. How would you extend this module next?**
In priority order: span-level explainability (which tokens/structure drove a given prediction); integrating it into the shared model registry and Streamlit UI alongside toxicity; live deployment; and — if pursuing the accuracy question further rather than the robustness one — the fuller replication from Q137.

**139. What's the biggest limitation of the fallacy module as it stands?**
Same category of limitation as the toxicity module's label-semantics ceiling (Q52/Q101), different specifics: the dataset is small enough that statistical rigor is required to trust any specific number, the OOD collapse is severe, and the flagship experiment's negative accuracy result — while well-diagnosed — means the module doesn't yet demonstrate an actual accuracy improvement from structure-awareness, only a robustness one.

**140. Tell me about a time you had to report a result you didn't expect or want.**
The structure-aware model losing to baseline on accuracy, after already fixing one real bug that could have explained it away — and it didn't. The response wasn't to keep hunting for a second bug to make the number flip, it was to run two more independent, pre-committed validation methods (clustering, paraphrase robustness) and report the full, nuanced picture, including the parts that didn't confirm the original hypothesis.

**141. How does LIME on the fallacy models differ from LIME on the toxicity model?**
Mechanically the same closure-based `predict_proba` pattern (`src/evaluation/explain.py`), extended for a 13-class transformer instead of a binary classical model: `top_labels=1` to explain only the model's actual top-predicted class per instance, since explaining all 13 classes would be slow and mostly noise for classes the model didn't predict.

**142. What did LIME show when you compared baseline and structure-aware on the same examples?**
A concrete, per-token version of what Phases 4 and 5 already showed numerically: baseline's top-attributed tokens are real content words (*dumb*, *hoax*, *summer*, *chocolate*) in 48/49 cases across 5 examples; structure-aware's are mask placeholders and connectives (*because*, *is*, *of*) in 22/49. Same finding, now visible token-by-token instead of only as an aggregate statistic — a genuinely useful complement, not a redundant restatement.

**143. Did you find any individual example where structure-aware actually won?**
Yes, worth having on hand rather than only citing the aggregate: "The Philippines is in poverty because of poor people" (true label: circular reasoning) — baseline mispredicted it as false causality, structure-aware got the true label right. The aggregate accuracy still favors baseline overall, but this is a concrete reminder that "loses on average" isn't "loses everywhere," and a good example to walk through if asked to defend the structure-aware approach's value despite the net-negative accuracy result.

**144. Why does the fallacy module get its own API endpoint instead of extending `/predict`?**
The response shape is genuinely different, not just a variant of the same thing — 13-class confidence plus a top-3 breakdown, versus a single binary `toxic_score`. Forcing both through one Pydantic response model means either a lossy shared schema or a pile of task-specific optional fields bolted onto one response. A second endpoint with its own `FallacyPredictResponse` keeps both contracts clean, and reuses the exact same per-model try/except registry pattern via a small refactor (`_populate_registry`, extracted so both registries share it) rather than duplicating that logic.

**145. Why expose both fallacy model variants in the UI instead of just shipping the more accurate one?**
Because the actual finding — accuracy vs. robustness trade-off — is more useful to a user (and a more honest product decision) shown, not decided for them. Letting someone paste the same argument into both models and see the difference is a more compelling demonstration of Phases 4-6's findings than a single silently-chosen "best" model would be.

**146. Tell me about a bug you found through actual UI testing rather than reading code.**
`_load()` in the Streamlit app discarded the hardcoded display name for the DistilBERT/RNN toxicity models — a pre-existing bug in code written before this extension, invisible on a read-through because each line looks locally reasonable. It only surfaced when the toxicity tab was driven in a real headless browser (Playwright) and the "Check" button was actually clicked: `predict_transformer` crashed trying to unpack a bare model object as `(model, tokenizer)`. This is exactly why this project's own standard is "test the golden path in a browser for UI changes," not "read the code and assume it's fine" — a static review of this function would very plausibly have missed it, the same way it evidently did the first time this code was written.

**147. How did you verify the fallacy API/UI integration actually worked, not just that it imported cleanly?**
Two independent checks: a live `curl` round-trip against the running FastAPI service (`/fallacy/predict` on the textbook ad-populum sentence "everyone believes this so it must be true" — correctly classified at 91-93% confidence by both variants, with the structure-aware response's `masked_text` field confirming the masking pipeline runs correctly through the deployed inference path, not just training), and a headless-browser Playwright run against the actual Streamlit app, screenshotting both tabs after real interaction (select model, type text, click button) — which is what caught Q146's bug.

**148. What did you find when preparing the Docker build for the fallacy module?**
No `.dockerignore` existed at all — every build was sending the entire project (`.git/`, raw dataset, results, notebooks) into the build context. Concretely costly with the fallacy work specifically: `COPY models/ models/` was about to ship all 9 fallacy model variants — the two actually deployed, plus 4 experimental multi-seed artifacts and a BERT-base backbone-comparison model, roughly 1.4GB of pure research artifacts with no deployment code path. Added a `.dockerignore` excluding both the generically-irrelevant directories and the specific unused model variants.

**149. Why not just merge the Dockerfile's separate RUN steps into one, like a Docker linter suggests?**
Because it would trade away the exact layer-caching benefit the file's `COPY` ordering already exists to preserve (documented at Q77-78) — separate `RUN` steps mean a future change to, say, the spaCy download doesn't force re-running the slow `pip install` layer too. A generic lint suggestion isn't automatically right for every codebase; this one conflicts with a deliberate, already-documented design choice.

**150. How did you verify the deployment build actually worked, not just that `docker build` exited 0?**
Ran the container and hit `/health`, `/predict`, and `/fallacy/predict` (both variants) directly over HTTP against the running container — confirming spaCy's baked-in model genuinely works inside the container (the structure-aware response's `masked_text` field came back correctly populated, not an error) and that the fallacy additions didn't break the existing toxicity endpoints. Building successfully and serving correctly are different claims; only the second one is what "it works" actually means.

**151. Is the fallacy module actually live/deployed right now?**
No — the image is built, verified, and ready, but pushing it to Render or HF Spaces needs account/login access that wasn't available in the environment this work was done in. Worth being precise about this distinction under questioning: "deployment-ready, verified locally" and "live in production" are different claims, and conflating them would be exactly the kind of overclaiming this project's own culture (§H, the bug-fixing story) argues against.

---

*151 questions. Answers are meant as a grounded starting point, not a script — the strongest interview answers here will reference the actual numbers and code paths from `DEVELOPER_GUIDE.md` and `CODE_WALKTHROUGH.md` from memory, not recite this document.*
