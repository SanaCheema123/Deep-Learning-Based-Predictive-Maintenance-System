"""Generate FD002 train/validation sequences and final-window test inputs only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.preprocess_fd002 import read_raw


def windows_for_frame(df: pd.DataFrame, features: list[str], window: int):
    xs, ys, ids = [], [], []
    for engine_id, engine in df.sort_values(["engine_id", "cycle"]).groupby("engine_id", sort=True):
        values = engine[features].to_numpy(dtype=np.float32)
        targets = engine["RUL_target"].to_numpy(dtype=np.float32)
        for end in range(len(engine)):
            seq = values[max(0, end - window + 1):end + 1]
            if len(seq) < window:
                seq = np.concatenate([np.repeat(seq[:1], window - len(seq), axis=0), seq], axis=0)
            xs.append(seq); ys.append(targets[end]); ids.append(int(engine_id))
    if not xs:
        raise ValueError("No sequences generated")
    return np.stack(xs), np.asarray(ys, np.float32), np.asarray(ids, np.int64)


def transform_raw_test(raw: pd.DataFrame, pre: dict, features: list[str]) -> pd.DataFrame:
    settings = pre["setting_features"]
    sensors = pre["sensor_features"]
    setting_scaled = pre["setting_scaler"].transform(raw[settings].astype(np.float64))
    regimes = pre["regime_model"].predict(setting_scaled)
    scaled_sensors = np.empty((len(raw), len(sensors)), dtype=np.float64)
    values = raw[sensors].to_numpy(dtype=np.float64)
    for regime, scaler in pre["regime_sensor_scalers"].items():
        mask = regimes == int(regime)
        if mask.any():
            scaled_sensors[mask] = scaler.transform(values[mask])
    result = raw[["engine_id", "cycle"]].copy()
    result.loc[:, settings] = setting_scaled
    result.loc[:, sensors] = scaled_sensors
    result["operating_regime"] = regimes.astype(np.int64)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=30)
    args = parser.parse_args()
    if args.window != 30:
        raise ValueError("FD002 preparation convention requires a 30-cycle window")
    root = Path(__file__).resolve().parents[2]
    out = root / "data/processed/FD002"
    seq_out = out / "sequences"
    seq_out.mkdir(parents=True, exist_ok=True)
    pre = joblib.load(out / "fd002_preprocessor.joblib")
    features = pre["feature_order"]
    for split in ("train", "validation"):
        frame = pd.read_csv(out / f"{split}_FD002_processed.csv")
        x, y, ids = windows_for_frame(frame, features, args.window)
        np.save(seq_out / f"X_{split}.npy", x)
        np.save(seq_out / f"y_{split}.npy", y)
        np.save(seq_out / f"{split}_engine_ids.npy", ids)

    # Official labels are deliberately not opened or loaded in this stage.
    raw_test = read_raw(root / "data/raw/test_FD002.txt")
    test = transform_raw_test(raw_test, pre, features)
    test_x, test_ids = [], []
    for engine_id, engine in test.sort_values(["engine_id", "cycle"]).groupby("engine_id", sort=True):
        values = engine[features].to_numpy(dtype=np.float32)
        seq = values[-args.window:]
        if len(seq) < args.window:
            seq = np.concatenate([np.repeat(seq[:1], args.window - len(seq), axis=0), seq], axis=0)
        test_x.append(seq); test_ids.append(int(engine_id))
    x_test = np.stack(test_x)
    ids_test = np.asarray(test_ids, dtype=np.int64)
    np.save(seq_out / "X_test.npy", x_test)
    np.save(seq_out / "test_engine_ids.npy", ids_test)

    meta = {
        "dataset": "FD002", "window_length": args.window, "feature_order": features,
        "feature_count": len(features), "training_window_policy": "all cycle-ending windows, left-padded with first row when shorter than 30",
        "official_test_policy": "one final 30-cycle window per engine; left-pad short engines with first row",
        "official_test_rul_values_loaded": False,
        "train_shape": list(np.load(seq_out / "X_train.npy", mmap_mode="r").shape),
        "validation_shape": list(np.load(seq_out / "X_validation.npy", mmap_mode="r").shape),
        "test_shape": list(x_test.shape), "test_engine_ids_sorted": bool(np.array_equal(ids_test, np.sort(ids_test))),
        "test_engine_count": len(ids_test),
        "short_test_engines_padded": int(sum(len(g) < args.window for _, g in test.groupby("engine_id"))),
        "target_cap": pre["rul_cap"],
    }
    (seq_out / "fd002_sequence_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
