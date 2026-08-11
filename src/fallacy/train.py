"""DistilBERT fine-tuning for logical fallacy classification (13-way, single-label).

Same shape as src/models/transformer.py's toxicity fine-tuning -- same base
model, same HF Trainer setup -- with num_labels=13 and macro-averaged metrics
instead of binary precision/recall (macro treats every fallacy class equally,
which matters here since classes are imbalanced: 39 `equivocation` examples
vs. 319 `faulty generalization`).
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
from src.fallacy.data import FALLACY_LABELS, ID2LABEL, LABEL2ID

DEFAULT_MODEL_NAME = "distilbert-base-uncased"
DEFAULT_MAX_LENGTH = 128
MAX_MASK_TOKEN_ID = 61  # highest [MSKn] id used across the structure-distilled splits


def build_tokenized_datasets(train_df, eval_df, tokenizer, max_length: int = DEFAULT_MAX_LENGTH):
    def _tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]].rename(columns={"label": "labels"}), preserve_index=False)
    eval_ds = Dataset.from_pandas(eval_df[["text", "label"]].rename(columns={"label": "labels"}), preserve_index=False)

    train_ds = train_ds.map(_tokenize, batched=True)
    eval_ds = eval_ds.map(_tokenize, batched=True)
    return train_ds, eval_ds


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision_macro": precision_score(labels, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, preds, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
    }


def train(
    train_df,
    eval_df,
    model_name: str = DEFAULT_MODEL_NAME,
    max_length: int = DEFAULT_MAX_LENGTH,
    epochs: int = 5,
    batch_size: int = 8,
    output_dir=None,
    use_cpu: bool = False,
    seed: int = None,
    add_mask_tokens: bool = False,
):
    seed = seed if seed is not None else config.RANDOM_SEED
    safe_model_name = model_name.replace("/", "__")
    output_dir = output_dir or (config.PROJECT_ROOT / "results" / f"fallacy_{safe_model_name}_seed{seed}_run")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(FALLACY_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    if add_mask_tokens:
        # Without this, "[MSK1]" isn't a real token to a pretrained tokenizer --
        # it shatters into WordPiece fragments ('[', 'ms', '##k', '##1', ']')
        # with no learned meaning, and MSK1 vs MSK2 become indistinguishable
        # after subword splitting. Registering them as real vocabulary entries
        # gives each placeholder one token with a learnable embedding.
        mask_tokens = [f"[MSK{i}]" for i in range(1, MAX_MASK_TOKEN_ID + 1)]
        num_added = tokenizer.add_tokens(mask_tokens)
        model.resize_token_embeddings(len(tokenizer))
        print(f"Registered {num_added} mask tokens as real vocabulary, resized embeddings to {len(tokenizer)}")

    train_ds, eval_ds = build_tokenized_datasets(train_df, eval_df, tokenizer, max_length)
    collator = DataCollatorWithPadding(tokenizer)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_strategy="epoch",
        report_to=[],
        seed=seed,
        use_cpu=use_cpu,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    print(f"Training device: {trainer.args.device}")
    trainer.train()
    metrics = trainer.evaluate()
    return trainer, tokenizer, metrics
