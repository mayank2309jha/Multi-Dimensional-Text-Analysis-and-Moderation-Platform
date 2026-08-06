"""Entry point for Stage 3-5: fine-tune DistilBERT.

Meant to run unchanged locally (MPS) or on Kaggle (CUDA):
    python train_transformer.py --sample-per-class 500 --epochs 3
    python train_transformer.py --data-path data/combined_data.csv --sample-per-class 50000
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.model_selection import train_test_split

from configs import config
from src.data.load import balanced_sample, clean, encode_labels, load_raw_data
from src.models.transformer import DEFAULT_MAX_LENGTH, DEFAULT_MODEL_NAME, train


def run(
    data_path=None,
    sample_per_class: int = 500,
    epochs: int = 3,
    batch_size: int = 32,
    max_length: int = DEFAULT_MAX_LENGTH,
    model_name: str = DEFAULT_MODEL_NAME,
):
    print(f"Loading raw data from {data_path or config.RAW_DATA_PATH} ...")
    df = load_raw_data(data_path)
    df = clean(df)
    df = balanced_sample(df, sample_per_class)
    df = encode_labels(df)
    print(f"Working set: {len(df)} rows ({sample_per_class}/class requested)")

    train_df, test_df = train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=df[config.LABEL_COLUMN]
    )

    start = time.perf_counter()
    trainer, tokenizer, metrics = train(
        train_df, test_df, model_name=model_name, max_length=max_length, epochs=epochs, batch_size=batch_size
    )
    elapsed = time.perf_counter() - start

    print(f"\nTotal train+eval time: {elapsed:.1f}s ({elapsed / epochs:.1f}s/epoch avg)")
    print("Final eval metrics:", metrics)
    return trainer, tokenizer, metrics, elapsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on the toxicity dataset")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--sample-per-class", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    args = parser.parse_args()

    run(args.data_path, args.sample_per_class, args.epochs, args.batch_size, args.max_length, args.model_name)
