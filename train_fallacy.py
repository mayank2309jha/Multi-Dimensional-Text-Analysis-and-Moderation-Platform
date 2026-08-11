"""Entry point: fine-tune DistilBERT on the LOGIC fallacy dataset (13-way classification).

    python train_fallacy.py --epochs 5
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.fallacy.data import load_dev, load_test, load_train
from src.fallacy.train import DEFAULT_MAX_LENGTH, DEFAULT_MODEL_NAME, train


def run(
    epochs: int = 5,
    batch_size: int = 8,
    max_length: int = DEFAULT_MAX_LENGTH,
    model_name: str = DEFAULT_MODEL_NAME,
    use_cpu: bool = False,
):
    train_df = load_train()
    dev_df = load_dev()
    test_df = load_test()
    print(f"Train: {len(train_df)}  Dev: {len(dev_df)}  Test: {len(test_df)}")
    print("Train label distribution:")
    print(train_df["label"].value_counts().sort_index())

    start = time.perf_counter()
    trainer, tokenizer, dev_metrics = train(
        train_df,
        dev_df,
        model_name=model_name,
        max_length=max_length,
        epochs=epochs,
        batch_size=batch_size,
        use_cpu=use_cpu,
    )
    elapsed = time.perf_counter() - start
    print(f"\nTotal train+eval time: {elapsed:.1f}s")
    print("Best dev metrics:", dev_metrics)

    from src.fallacy.train import build_tokenized_datasets, compute_metrics

    _, test_ds = build_tokenized_datasets(train_df, test_df, tokenizer, max_length)
    test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")
    print("Held-out test metrics:", test_metrics)

    return trainer, tokenizer, dev_metrics, test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on the LOGIC fallacy dataset")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training (avoids MPS shared-memory contention)")
    args = parser.parse_args()

    run(args.epochs, args.batch_size, args.max_length, args.model_name, use_cpu=args.cpu)
