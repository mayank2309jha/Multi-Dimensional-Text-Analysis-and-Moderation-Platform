# Deployment

Two independent pieces:
- `api.py` — FastAPI inference service. Toxicity: `/predict`, `/health`, `/models`. Fallacy (separate registry, separate response shape — see `DEVELOPER_GUIDE.md` §28): `/fallacy/predict`, `/fallacy/models`.
- `streamlit_app.py` — demo UI, two tabs (Toxicity Moderation, Logical Fallacy Detection). Runs standalone (loads models in-process) unless `API_URL` is set, in which case it calls the FastAPI service instead.

Both serve **whichever of the trained models are actually present** — each
loads independently at startup, so one missing/broken doesn't take the others
down. `GET /models` / `GET /fallacy/models` show what's available and why the rest aren't. `POST /predict`
picks the best available toxicity model by default (`distilbert` > `rnn` > `classical`); `POST /fallacy/predict`
defaults to `fallacy_baseline` (higher accuracy) over `fallacy_structaware` (far more robust to paraphrasing —
see `DEVELOPER_GUIDE.md` §24-26). Pass `{"model": "..."}` to force one.

| model key | needs | produced by |
|---|---|---|
| `classical` | `models/model_bundle.joblib` | `python main.py` (saves the best classical model automatically) |
| `distilbert` | `models/distilbert/` (config + weights + tokenizer) | `kaggle/toxic_chat_distilbert_finetune.ipynb`, downloaded from Kaggle's Output tab |
| `rnn` | `models/rnn/model.keras` **and** `models/rnn/vocabulary.json` | `kaggle/toxic_chat_rnn_finetune.ipynb` — the vocabulary file is a separate save step (the `TextVectorization` layer isn't part of the saved model), only added to the notebook after the first run, so re-download if your copy predates that |
| `fallacy_baseline` | `models/fallacy_distilbert/` | `python train_fallacy.py` |
| `fallacy_structaware` | `models/fallacy_structaware_seed42/` | `python apply_structure_distillation.py` then `python run_phase4_experiments.py` — also needs spaCy's `en_core_web_sm` model installed (`python -m spacy download en_core_web_sm`), baked into the Docker image at build time the same way NLTK's corpora are |

## Run locally

```bash
# UI only (simplest — no separate API process)
streamlit run deployment/streamlit_app.py

# API + UI as two services
uvicorn deployment.api:app --reload --port 8000
API_URL=http://localhost:8000 streamlit run deployment/streamlit_app.py
```

## Deploy: Hugging Face Spaces (free, recommended for the demo)

Simplest path — one Space running Streamlit only, model loaded in-process, no separate backend to host.

1. Create a Space → SDK: **Streamlit**.
2. Push `deployment/streamlit_app.py` as the Space's `app.py` (or set `app_file: deployment/streamlit_app.py` in the Space's README front matter), plus `src/`, `configs/`, `deployment/model_io.py`, `deployment/inference.py`, `requirements.txt`, and whichever of `models/model_bundle.joblib` / `models/distilbert/` / `models/rnn/` you want served (all three works, but `models/distilbert/`'s `model.safetensors` alone is ~270MB — check the Space's storage limits on the free tier before pushing all of it).
3. Space README needs this YAML front matter:
   ```yaml
   ---
   title: Chat Toxicity Detector
   sdk: streamlit
   app_file: deployment/streamlit_app.py
   ---
   ```
4. Push. Free CPU tier is enough for `classical` and `rnn`; `distilbert` on CPU is slower per-request but still fine for a demo (no GPU needed at this traffic scale).

This lightweight path deliberately stays **toxicity-only, classical model** — the fallacy module's two DistilBERT variants (~256MB each) plus spaCy's model would push well past what's comfortable on a free-tier Space alongside everything else. The full multi-model + fallacy experience lives on the Render/Docker path below instead.

## Deploy: Render free tier (full multi-model + fallacy service)

1. New Web Service → point at this repo.
2. Build: `docker build -f deployment/Dockerfile .` (Render auto-detects the Dockerfile). `.dockerignore` excludes the raw dataset, results/notebooks, and the experimental multi-seed/backbone model variants from the build context — only the actually-served artifacts (`model_bundle.joblib`, `distilbert/`, `rnn/`, `fallacy_distilbert/`, `fallacy_structaware_seed42/`) get copied into the image. Built and smoke-tested locally: 1.95GB image, all three toxicity paths and both fallacy variants verified working inside the container, including spaCy's baked-in model for the structure-aware path.
3. Render's free tier spins the container down when idle and cold-starts on the next request — fine for a resume demo, not for anything latency-sensitive.
4. Point the Streamlit Space's `API_URL` env var at the resulting Render URL if you want the two-service architecture instead of in-process loading.
