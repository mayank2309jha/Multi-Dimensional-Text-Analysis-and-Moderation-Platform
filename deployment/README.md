# Deployment

Two independent pieces:
- `api.py` — FastAPI inference service (`/predict`, `/health`, `/models`)
- `streamlit_app.py` — demo UI. Runs standalone (loads models in-process) unless `API_URL` is set, in which case it calls the FastAPI service instead.

Both serve **whichever of the three trained models are actually present** — each
loads independently at startup, so one missing/broken doesn't take the others
down. `GET /models` shows what's available and why the rest aren't. `POST /predict`
picks the best available by default (`distilbert` > `rnn` > `classical`), or pass
`{"model": "classical"}` to force one.

| model key | needs | produced by |
|---|---|---|
| `classical` | `models/model_bundle.joblib` | `python main.py` (saves the best classical model automatically) |
| `distilbert` | `models/distilbert/` (config + weights + tokenizer) | `kaggle/toxic_chat_distilbert_finetune.ipynb`, downloaded from Kaggle's Output tab |
| `rnn` | `models/rnn/model.keras` **and** `models/rnn/vocabulary.json` | `kaggle/toxic_chat_rnn_finetune.ipynb` — the vocabulary file is a separate save step (the `TextVectorization` layer isn't part of the saved model), only added to the notebook after the first run, so re-download if your copy predates that |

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

## Deploy: Render free tier (if you want the FastAPI service hosted separately)

1. New Web Service → point at this repo.
2. Build: `docker build -f deployment/Dockerfile .` (Render auto-detects the Dockerfile).
3. Render's free tier spins the container down when idle and cold-starts on the next request — fine for a resume demo, not for anything latency-sensitive.
4. Point the Streamlit Space's `API_URL` env var at the resulting Render URL if you want the two-service architecture instead of in-process loading.
