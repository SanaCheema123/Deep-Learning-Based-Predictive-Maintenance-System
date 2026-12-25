"""Build corrected FD001 official-test windows without reading RUL labels."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.generate_sequences import FEATURES as GENERATOR_FEATURES


def read_raw(path: Path) -> pd.DataFrame:
    columns = ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != 26:
        raise ValueError(f"Expected 26 FD001 test columns; found {df.shape[1]}")
    df.columns = columns
    df["engine_id"] = df.engine_id.astype(np.int64)
    df["cycle"] = df.cycle.astype(np.int64)
    return df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def assert_saved_sequence_mapping(root: Path, feature_order: list[str]) -> dict:
    checks = {}
    for split in ("train", "validation"):
        csv_path = root / f"data/processed/{split}_FD001_processed.csv"
        npz_path = root / f"data/processed/{split}_FD001_sequences.npz"
        frame = pd.read_csv(csv_path).sort_values(["engine_id", "cycle"]).reset_index(drop=True)
        with np.load(npz_path, allow_pickle=False) as saved:
            x, saved_ids = saved["X"], saved["engine_id"]
        if x.shape[1:] != (30, len(feature_order)) or len(x) != len(frame):
            raise ValueError(f"Saved {split} sequence dimensions do not match source data")
        named = frame[feature_order].to_numpy(dtype=np.float32)
        exact = np.array_equal(x[:, -1, :], named)
        ids_match = np.array_equal(saved_ids, frame.engine_id.to_numpy())
        if not exact or not ids_match:
            raise ValueError(f"Saved {split} sequences do not match generator feature mapping/rows")
        checks[split] = {"shape": list(x.shape), "last_timestep_exactly_matches_named_csv_columns": exact,
                         "engine_id_rows_match": ids_match}
    return checks


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out = root / "reports/FD001/corrected_official_test"
    targets = [out / "corrected_test_sequences.npy", out / "corrected_test_engine_ids.npy",
               out / "corrected_preprocessing_metadata.json"]
    existing = [str(p) for p in targets if p.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite corrected intermediate artifacts: {existing}")

    pre_path = root / "data/processed/fd001_preprocessor.joblib"
    pre = joblib.load(pre_path)
    scaler = pre["scaler"]
    scaler_order = list(pre["feature_columns"])
    fitted_order = list(scaler.feature_names_in_)
    feature_order = list(GENERATOR_FEATURES)
    saved_meta_path = root / "reports/explainability/FD001/dataset_metadata.json"
    saved_meta = json.loads(saved_meta_path.read_text(encoding="utf-8"))
    if saved_meta["raw_feature_order"] != feature_order:
        raise ValueError("Saved FD001 sequence metadata disagrees with the sequence generator")
    if scaler_order != fitted_order:
        raise ValueError("Saved preprocessor feature order differs from StandardScaler fitted order")
    if len(feature_order) != 18:
        raise ValueError(f"Unexpected sequence feature count {len(feature_order)}")
    mapping_checks = assert_saved_sequence_mapping(root, feature_order)

    raw = read_raw(root / "data/raw/test_FD001.txt")
    ids = np.sort(raw.engine_id.unique()).astype(np.int64)
    if not np.array_equal(ids, raw.engine_id.drop_duplicates().to_numpy(dtype=np.int64)):
        raise ValueError("Raw test engine order is not ascending after sorting")
    if len(ids) != 100:
        raise ValueError(f"Expected 100 FD001 test engines, found {len(ids)}")
    scaler_index = {name: i for i, name in enumerate(scaler_order)}
    scaled_features = set(scaler_order)
    unscaled_features = [name for name in feature_order if name not in scaled_features]
    if unscaled_features != ["sensor_10"]:
        raise ValueError(f"Unexpected model features outside scaler fit columns: {unscaled_features}")

    windows = []
    channel_provenance = []
    for channel, feature in enumerate(feature_order):
        channel_provenance.append({"channel": channel, "feature": feature,
                                   "source": "raw named column (not a scaler fit feature)" if feature not in scaled_features
                                   else f"StandardScaler output column {scaler_index[feature]} from fitted order"})
    for engine_id in ids:
        engine = raw.loc[raw.engine_id == engine_id].sort_values("cycle")
        # Critical: scaler input remains exactly in its fitted named-column order.
        scaled = scaler.transform(engine.loc[:, scaler_order].astype(np.float64))
        by_name = {name: scaled[:, i] for i, name in enumerate(scaler_order)}
        by_name.update({name: engine[name].to_numpy(dtype=np.float64) for name in unscaled_features})
        model_values = np.column_stack([by_name[name] for name in feature_order]).astype(np.float32)
        seq = model_values[-30:]
        if len(seq) < 30:
            seq = np.concatenate([np.repeat(seq[:1], 30 - len(seq), axis=0), seq], axis=0)
        if seq.shape != (30, len(feature_order)):
            raise ValueError(f"Bad corrected window for engine {engine_id}: {seq.shape}")
        windows.append(seq)
    corrected = np.stack(windows)
    if corrected.shape != (len(ids), 30, 18) or not np.isfinite(corrected).all():
        raise ValueError(f"Corrected test sequences invalid: {corrected.shape}")

    out.mkdir(parents=True, exist_ok=True)
    np.save(targets[0], corrected)
    np.save(targets[1], ids)
    metadata = {
        "dataset": "FD001", "official_test_labels_accessed": False,
        "test_raw_path": "data/raw/test_FD001.txt", "preprocessor_path": "data/processed/fd001_preprocessor.joblib",
        "saved_sequence_metadata_path": "reports/explainability/FD001/dataset_metadata.json",
        "input_channel_order_source": "src.data.generate_sequences.FEATURES, cross-checked against saved train/validation arrays and XAI dataset metadata",
        "model_input_feature_order": feature_order,
        "scaler_fitted_feature_order": fitted_order,
        "scaler_input_order_used_for_test": scaler_order,
        "scaler_was_refit": False,
        "scaler_transform_applied_only_to_fitted_feature_columns": True,
        "unscaled_model_features_inserted_by_name": unscaled_features,
        "channel_provenance": channel_provenance,
        "saved_train_validation_sequence_checks": mapping_checks,
        "test_engine_count": len(ids), "test_engine_ids_sorted": bool(np.array_equal(ids, np.sort(ids))),
        "test_engine_ids": ids.tolist(), "window_length": 30,
        "window_policy": "final 30 cycles, left-pad by repeating first observed row if shorter",
        "shape": list(corrected.shape), "finite": bool(np.isfinite(corrected).all()),
    }
    targets[2].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"shape": list(corrected.shape), "engine_count": len(ids),
                      "model_feature_order": feature_order, "scaler_fitted_order": fitted_order,
                      "scaler_refit": False, "labels_accessed": False,
                      "saved_files": [str(p.relative_to(root)) for p in targets]}, indent=2))


if __name__ == "__main__":
    main()
