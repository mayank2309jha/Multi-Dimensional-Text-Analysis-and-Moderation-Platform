"""One-off: concatenate the raw Sensai parquet files into data/combined_data.csv.

Run once after downloading the dataset (chats_flagged_*.parquet /
chats_nonflag_*.parquet) into data/. Downstream code (src/data/load.py,
main.py) reads the single combined CSV, matching the original notebooks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from configs import config


def combine():
    files = sorted(config.DATA_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files found in {config.DATA_DIR}")

    frames = []
    for f in files:
        df = pd.read_parquet(f, columns=["body", "label"])
        frames.append(df)
        print(f"  {f.name}: {len(df)} rows")

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(config.RAW_DATA_PATH, index=False)
    print(f"\nWrote {len(combined)} rows to {config.RAW_DATA_PATH}")
    return combined


if __name__ == "__main__":
    combine()
