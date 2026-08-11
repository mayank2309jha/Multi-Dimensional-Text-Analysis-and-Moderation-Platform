"""Phase 3: apply structure distillation to every LOGIC split, save as new CSVs.

    python apply_structure_distillation.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from configs import config
from src.fallacy.data import load_climate_test, load_dev, load_test, load_train
from src.fallacy.structure import distill_dataframe, get_nlp

OUT_DIR = config.DATA_DIR / "fallacy"


def run():
    nlp = get_nlp()
    splits = {
        "train_structaware.csv": load_train(),
        "dev_structaware.csv": load_dev(),
        "test_structaware.csv": load_test(),
        "climate_structaware.csv": load_climate_test(),
    }
    for filename, df in splits.items():
        start = time.perf_counter()
        distilled = distill_dataframe(df, nlp=nlp)
        elapsed = time.perf_counter() - start
        out_path = OUT_DIR / filename
        distilled.to_csv(out_path, index=False)
        avg_orig_len = df["text"].str.split().str.len().mean()
        avg_mask_len = distilled["text"].str.split().str.len().mean()
        print(f"{filename}: {len(df)} rows in {elapsed:.1f}s -> {out_path}")
        print(f"  avg words/example: original={avg_orig_len:.1f}  structure-distilled={avg_mask_len:.1f}")


if __name__ == "__main__":
    run()
