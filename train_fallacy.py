"""Entry point: fine-tune a transformer on the LOGIC fallacy dataset (13-way classification).

    python train_fallacy.py --epochs 5
    python train_fallacy.py --model-name bert-base-uncased --seed 1 --metrics-out results/runs/bert_seed1.json
    python train_fallacy.py --train-csv data/fallacy/train_structaware.csv --dev-csv ... --test-csv ...

--train-csv/--dev-csv/--test-csv override the default LOGIC loaders with
alternate CSVs (text,label columns) -- used for structure-distilled data
in Phase 4 without touching src/fallacy/data.py's canonical loaders.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from src.fallacy.data import load_dev, load_test, load_train
from src.fallacy.train import DEFAULT_MAX_LENGTH, DEFAULT_MODEL_NAME, train


def run(
    epochs: int = 5,
    batch_size: int = 8,
    max_length: int = DEFAULT_MAX_LENGTH,
    model_name: str = DEFAULT_MODEL_NAME,
    use_cpu: bool = False,
    seed: int = None,
    train_csv: str = None,
    dev_csv: str = None,
    test_csv: str = None,
    save_model_dir: str = None,
    add_mask_tokens: bool = False,
):
    train_df = pd.read_csv(train_csv) if train_csv else load_train()
    dev_df = pd.read_csv(dev_csv) if dev_csv else load_dev()
    test_df = pd.read_csv(test_csv) if test_csv else load_test()
    print(f"Train: {len(train_df)}  Dev: {len(dev_df)}  Test: {len(test_df)}  (model={model_name}, seed={seed})")

    start = time.perf_counter()
    trainer, tokenizer, dev_metrics = train(
        train_df,
        dev_df,
        model_name=model_name,
        max_length=max_length,
        epochs=epochs,
        batch_size=batch_size,
        use_cpu=use_cpu,
        seed=seed,
        add_mask_tokens=add_mask_tokens,
    )
    elapsed = time.perf_counter() - start
    print(f"\nTotal train+eval time: {elapsed:.1f}s")
    print("Best dev metrics:", dev_metrics)

    from src.fallacy.train import build_tokenized_datasets

    _, test_ds = build_tokenized_datasets(train_df, test_df, tokenizer, max_length)
    test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")
    print("Held-out test metrics:", test_metrics)

    if save_model_dir:
        Path(save_model_dir).mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(save_model_dir)
        tokenizer.save_pretrained(save_model_dir)
        print(f"Saved final model to {save_model_dir}")

    return trainer, tokenizer, dev_metrics, test_metrics, elapsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune a transformer on the LOGIC fallacy dataset")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training (avoids MPS shared-memory contention)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train-csv", type=str, default=None)
    parser.add_argument("--dev-csv", type=str, default=None)
    parser.add_argument("--test-csv", type=str, default=None)
    parser.add_argument("--save-model-dir", type=str, default=None)
    parser.add_argument("--metrics-out", type=str, default=None, help="Path to write dev/test metrics as JSON")
    parser.add_argument("--add-mask-tokens", action="store_true", help="Register [MSKn] as real vocabulary tokens (for structure-distilled input)")
    args = parser.parse_args()

    _, _, dev_metrics, test_metrics, elapsed = run(
        args.epochs,
        args.batch_size,
        args.max_length,
        args.model_name,
        use_cpu=args.cpu,
        seed=args.seed,
        train_csv=args.train_csv,
        dev_csv=args.dev_csv,
        test_csv=args.test_csv,
        save_model_dir=args.save_model_dir,
        add_mask_tokens=args.add_mask_tokens,
    )

    if args.metrics_out:
        Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.metrics_out, "w") as f:
            json.dump(
                {
                    "model_name": args.model_name,
                    "seed": args.seed,
                    "elapsed_seconds": elapsed,
                    "dev_metrics": dev_metrics,
                    "test_metrics": test_metrics,
                },
                f,
                indent=2,
                default=float,
            )
        print(f"Metrics written to {args.metrics_out}")
