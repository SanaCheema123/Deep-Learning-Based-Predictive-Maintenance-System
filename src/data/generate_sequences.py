"""Build engine-local sliding windows from the prepared FD001 CSV files."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ["setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22) if i not in {1, 5, 16, 18, 19, 20}]


def make_sequences(csv_path: Path, window: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    required = {"engine_id", "cycle", "RUL_target", *FEATURES}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} missing columns: {sorted(missing)}")
    if window < 1:
        raise ValueError("window must be positive")
    xs, ys, ids = [], [], []
    for engine_id, engine in df.sort_values(["engine_id", "cycle"]).groupby("engine_id", sort=True):
        values = engine[FEATURES].to_numpy(dtype=np.float32)
        targets = engine["RUL_target"].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all() or not np.isfinite(targets).all():
            raise ValueError(f"Non-finite values in engine {engine_id}")
        # Pad short engines with their first observed row; no window crosses engines.
        for end in range(len(engine)):
            start = max(0, end - window + 1)
            seq = values[start:end + 1]
            if len(seq) < window:
                seq = np.concatenate([np.repeat(seq[:1], window - len(seq), axis=0), seq])
            xs.append(seq)
            ys.append(targets[end])
            ids.append(engine_id)
    if not xs:
        raise ValueError(f"No sequences generated from {csv_path}")
    x, y, engine_ids = np.stack(xs), np.asarray(ys, dtype=np.float32), np.asarray(ids)
    assert x.shape[1:] == (window, len(FEATURES)) and y.shape == (len(x),)
    return x, y, engine_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=30)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "data" / "processed"
    for split in ("train", "validation"):
        x, y, engine_ids = make_sequences(root / f"{split}_FD001_processed.csv", args.window)
        output = root / f"{split}_FD001_sequences.npz"
        np.savez_compressed(output, X=x, y=y, engine_id=engine_ids)
        print(f"{output}: X={x.shape}, y={y.shape}, target=[{y.min():.1f}, {y.max():.1f}], engines={len(np.unique(engine_ids))}")


if __name__ == "__main__":
    main()
