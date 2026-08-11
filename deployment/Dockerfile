FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "import nltk; [nltk.download(p, quiet=True) for p in ['punkt_tab', 'punkt', 'stopwords', 'wordnet', 'omw-1.4']]"
RUN python -m spacy download en_core_web_sm

COPY configs/ configs/
COPY src/ src/
COPY deployment/ deployment/
COPY models/ models/

EXPOSE 8000
CMD ["uvicorn", "deployment.api:app", "--host", "0.0.0.0", "--port", "8000"]
