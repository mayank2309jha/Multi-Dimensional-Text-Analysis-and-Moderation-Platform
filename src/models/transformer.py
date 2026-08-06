"""DistilBERT fine-tuning for toxicity classification.

Deliberately does NOT reuse src/data/preprocess.preprocess_text — that
pipeline (lowercase, strip, stem+lemmatize, stopword removal) was built for
TF-IDF/classical models. Feeding stemmed root-form text into a subword
tokenizer trained on natural, cased language actively hurts it. Transformers
get raw text, only lightly cleaned.

Same script is meant to run unchanged locally (MPS) or on Kaggle (CUDA) —
device selection is handled by the HF Trainer/TrainingArguments, not here.
"""
import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from configs import config

DEFAULT_MODEL_NAME = "distilbert-base-uncased"
DEFAULT_MAX_LENGTH = 64


def build_tokenized_datasets(train_df, test_df, tokenizer, max_length: int = DEFAULT_MAX_LENGTH):
    def _tokenize(batch):
        return tokenizer(batch[config.TEXT_COLUMN], truncation=True, max_length=max_length)

    train_ds = Dataset.from_pandas(
        train_df[[config.TEXT_COLUMN, config.LABEL_COLUMN]].rename(columns={config.LABEL_COLUMN: "labels"}),
        preserve_index=False,
    )
    test_ds = Dataset.from_pandas(
        test_df[[config.TEXT_COLUMN, config.LABEL_COLUMN]].rename(columns={config.LABEL_COLUMN: "labels"}),
        preserve_index=False,
    )

    train_ds = train_ds.map(_tokenize, batched=True)
    test_ds = test_ds.map(_tokenize, batched=True)
    return train_ds, test_ds


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
    }


def train(
    train_df,
    test_df,
    model_name: str = DEFAULT_MODEL_NAME,
    max_length: int = DEFAULT_MAX_LENGTH,
    epochs: int = 3,
    batch_size: int = 32,
    output_dir=None,
):
    output_dir = output_dir or (config.PROJECT_ROOT / "results" / "distilbert_run")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    train_ds, test_ds = build_tokenized_datasets(train_df, test_df, tokenizer, max_length)
    collator = DataCollatorWithPadding(tokenizer)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="no",
        logging_strategy="epoch",
        report_to=[],
        seed=config.RANDOM_SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    print(f"Training device: {trainer.args.device}")
    trainer.train()
    metrics = trainer.evaluate()
    return trainer, tokenizer, metrics
