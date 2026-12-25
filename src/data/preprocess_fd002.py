"""Prepare FD002 train/validation data with training-only, regime-aware scaling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RAW_COLUMNS = ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]


def read_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"Expected 26 columns in {path}, found {df.shape[1]}")
    df.columns = RAW_COLUMNS
    if df.isna().any().any() or not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError(f"Missing or non-finite raw values in {path}")
    df["engine_id"] = df["engine_id"].astype(np.int64)
    df["cycle"] = df["cycle"].astype(np.int64)
    return df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rul-cap", type=int, default=125, help="Positive cap for training-derived targets; default 125")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--regimes", type=int, default=6, help="Operating-setting clusters; FD002 README documents six conditions")
    args = parser.parse_args()
    if args.rul_cap <= 0 or args.regimes < 1 or not 0 < args.validation_fraction < 1:
        parser.error("rul-cap and regimes must be positive; validation-fraction must be between 0 and 1")

    root = Path(__file__).resolve().parents[2]
    train_raw = read_raw(root / "data/raw/train_FD002.txt")
    # Test inputs are validated for shape only. No test statistic is used to fit preprocessing.
    test_raw = read_raw(root / "data/raw/test_FD002.txt")
    out = root / "data/processed/FD002"
    out.mkdir(parents=True, exist_ok=True)

    all_train_ids = np.sort(train_raw.engine_id.unique())
    train_ids, validation_ids = train_test_split(
        all_train_ids, test_size=args.validation_fraction, random_state=args.seed, shuffle=True
    )
    train_ids, validation_ids = np.sort(train_ids), np.sort(validation_ids)
    train = train_raw[train_raw.engine_id.isin(train_ids)].copy()
    validation = train_raw[train_raw.engine_id.isin(validation_ids)].copy()
    # Each complete training trajectory supplies its own endpoint; no official test RUL is read.
    for frame in (train, validation):
        endpoint = frame.groupby("engine_id")["cycle"].transform("max")
        frame["RUL"] = endpoint - frame["cycle"]
        frame["RUL_target"] = frame["RUL"].clip(upper=args.rul_cap)

    # Detect constants using only the training partition, never the validation or test rows.
    constant_sensors = [c for c in SENSORS if train[c].nunique(dropna=False) <= 1]
    sensor_features = [c for c in SENSORS if c not in constant_sensors]
    feature_order = SETTINGS + sensor_features

    # Six operating regimes are inferred from settings in the training partition only.
    setting_scaler = StandardScaler().fit(train[SETTINGS].astype(np.float64))
    setting_train_scaled = setting_scaler.transform(train[SETTINGS].astype(np.float64))
    regime_model = KMeans(n_clusters=args.regimes, random_state=args.seed, n_init=10)
    train_regime = regime_model.fit_predict(setting_train_scaled)
    regime_scalers: dict[int, StandardScaler] = {}
    regime_training_counts: dict[str, int] = {}
    for regime in range(args.regimes):
        mask = train_regime == regime
        if not mask.any():
            raise RuntimeError(f"No training rows assigned to operating regime {regime}")
        scaler = StandardScaler().fit(train.loc[mask, sensor_features].to_numpy(dtype=np.float64))
        regime_scalers[regime] = scaler
        regime_training_counts[str(regime)] = int(mask.sum())

    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        settings_scaled = setting_scaler.transform(frame[SETTINGS].astype(np.float64))
        regimes = regime_model.predict(settings_scaled)
        result[SETTINGS] = pd.DataFrame(settings_scaled, index=result.index, columns=SETTINGS)
        sensor_values = np.empty((len(frame), len(sensor_features)), dtype=np.float64)
        raw_sensors = frame[sensor_features].to_numpy(dtype=np.float64)
        for regime in range(args.regimes):
            mask = regimes == regime
            if mask.any():
                sensor_values[mask] = regime_scalers[regime].transform(raw_sensors[mask])
        result[sensor_features] = pd.DataFrame(sensor_values, index=result.index, columns=sensor_features)
        result["operating_regime"] = regimes.astype(np.int64)
        return result

    train_out = transform(train)
    validation_out = transform(validation)
    train_out.to_csv(out / "train_FD002_processed.csv", index=False)
    validation_out.to_csv(out / "validation_FD002_processed.csv", index=False)
    preprocessor = {
        "dataset": "FD002", "feature_order": feature_order, "setting_features": SETTINGS,
        "sensor_features": sensor_features, "constant_sensors_from_training_split": constant_sensors,
        "rul_cap": args.rul_cap, "window_convention": "30-cycle engine-local windows",
        "split_seed": args.seed, "validation_fraction": args.validation_fraction,
        "regime_count": args.regimes, "regime_method": "KMeans on standardized operating settings",
        "setting_scaler": setting_scaler, "regime_model": regime_model,
        "regime_sensor_scalers": regime_scalers,
        "regime_training_row_counts": regime_training_counts,
        "scaler_fit_scope": "training engine rows only",
        "official_test_rul_used": False,
    }
    joblib.dump(preprocessor, out / "fd002_preprocessor.joblib")
    (out / "fd002_feature_order.json").write_text(json.dumps({
        "dataset": "FD002", "feature_order": feature_order,
        "setting_features": SETTINGS, "sensor_features": sensor_features,
        "constant_sensors_removed": constant_sensors,
    }, indent=2), encoding="utf-8")
    split_metadata = {
        "dataset": "FD002", "seed": args.seed, "validation_fraction": args.validation_fraction,
        "train_engine_ids": train_ids.tolist(), "validation_engine_ids": validation_ids.tolist(),
        "train_engine_count": len(train_ids), "validation_engine_count": len(validation_ids),
        "train_row_count": len(train_out), "validation_row_count": len(validation_out),
        "train_engine_ids_disjoint_from_validation": not bool(set(train_ids) & set(validation_ids)),
        "rul_definition": "max cycle within each complete FD002 training engine minus current cycle",
        "rul_cap": args.rul_cap, "official_test_data_used_for_fit_or_selection": False,
        "feature_order": feature_order, "constant_sensors_removed": constant_sensors,
        "regime_count": args.regimes, "regime_training_row_counts": regime_training_counts,
        "official_test_input_engine_count_seen_for_shape_only": int(test_raw.engine_id.nunique()),
    }
    (out / "fd002_split_metadata.json").write_text(json.dumps(split_metadata, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(out), "train_engines": len(train_ids),
                      "validation_engines": len(validation_ids), "features": len(feature_order),
                      "constant_sensors_removed": constant_sensors,
                      "regime_training_row_counts": regime_training_counts,
                      "test_input_engine_count_checked_without_labels": int(test_raw.engine_id.nunique())}, indent=2))


if __name__ == "__main__":
    main()
