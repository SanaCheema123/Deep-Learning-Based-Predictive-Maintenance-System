"""Evaluate existing FD001 checkpoints on corrected feature-aligned test windows."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.data.generate_sequences import FEATURES
from src.models.lstm_model import LSTMRegressor
from src.models.tcn_model import TCNRegressor
from src.models.xgboost_model import sequence_features
from src.training.evaluate_fd001_test import nasa_phm_score
from src.training.prepare_fd001_corrected_test import read_raw

MODELS = {
    "LSTM": {"old_predictions": "reports/fd001_official_test_predictions.csv",
             "old_metrics": "reports/fd001_official_test_metrics.json",
             "checkpoint": "models/lstm_fd001_best.pt"},
    "XGBoost": {"old_predictions": "reports/xgboost_official_test_predictions.csv",
                "old_metrics": "reports/xgboost_official_test_metrics.json",
                "checkpoint": "models/xgboost_fd001.json"},
    "TCN baseline": {"old_predictions": "reports/tcn_official_test_predictions.csv",
                      "old_metrics": "reports/tcn_official_test_metrics.json",
                      "checkpoint": "models/tcn_fd001_best.pt"},
    "TCN selected": {"old_predictions": "reports/tcn_selected_official_test/predictions.csv",
                      "old_metrics": "reports/tcn_selected_official_test/metrics.json",
                      "checkpoint": "experiments/tcn/tcn_h32_d0.1_lr0.001_b64_cap125_s42/best.pt"},
}


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    residual = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    return {"samples": int(len(actual)), "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
            "r2": float(r2_score(actual, predicted)),
            "nasa_phm_score": float(nasa_phm_score(actual, predicted)),
            "bias_prediction_minus_actual": float(np.mean(residual)),
            "residual_std_population": float(np.std(residual)),
            "overprediction_count": int(np.count_nonzero(residual > 0)),
            "underprediction_count": int(np.count_nonzero(residual < 0)),
            "exact_prediction_count": int(np.count_nonzero(residual == 0))}


def torch_predictions(model, x: np.ndarray) -> np.ndarray:
    model.eval(); parts = []
    with torch.no_grad():
        for i in range(0, len(x), 128):
            parts.append(model(torch.from_numpy(x[i:i + 128].astype(np.float32))).numpy())
    return np.concatenate(parts).reshape(-1)


def predict_all(root: Path, x: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    preds, checks = {}, {}
    # Existing checkpoints are loaded read-only. No optimizer or training path is invoked.
    for name, path in (("LSTM", root / MODELS["LSTM"]["checkpoint"]),
                       ("TCN baseline", root / MODELS["TCN baseline"]["checkpoint"]),
                       ("TCN selected", root / MODELS["TCN selected"]["checkpoint"])):
        ck = torch.load(path, map_location="cpu", weights_only=False); c = ck["config"]
        if name == "LSTM":
            if c.get("hidden_size") != 64 or c.get("num_layers") != 1:
                raise ValueError("Unexpected saved LSTM configuration")
            model = LSTMRegressor(18, c["hidden_size"], c["num_layers"], c["dropout"])
        else:
            model = TCNRegressor(18, c["hidden_channels"], c["num_levels"], c["kernel_size"], c["dropout"])
        model.load_state_dict(ck["model_state_dict"]); model.eval()
        one = torch_predictions(model, x); two = torch_predictions(model, x)
        preds[name] = one
        checks[name] = {"checkpoint": str(path.relative_to(root)), "loaded": True,
                        "input_features": 18, "repeat_predictions_identical": bool(np.array_equal(one, two)),
                        "max_repeat_difference": float(np.max(np.abs(one - two))),
                        "checkpoint_sha256_before": __import__("hashlib").sha256(path.read_bytes()).hexdigest()}
    path = root / MODELS["XGBoost"]["checkpoint"]
    model = XGBRegressor(); model.load_model(path)
    features, feature_names = sequence_features(x)
    if features.shape[1] != 6 * 18:
        raise ValueError(f"Unexpected XGBoost temporal feature count: {features.shape[1]}")
    one = model.predict(features); two = model.predict(features)
    preds["XGBoost"] = one
    checks["XGBoost"] = {"checkpoint": str(path.relative_to(root)), "loaded": True,
                         "input_sequence_features": 18, "temporal_feature_count": len(feature_names),
                         "temporal_feature_blocks": ["latest", "mean", "std", "min", "max", "slope"],
                         "repeat_predictions_identical": bool(np.array_equal(one, two)),
                         "max_repeat_difference": float(np.max(np.abs(one - two))),
                         "checkpoint_sha256_before": __import__("hashlib").sha256(path.read_bytes()).hexdigest()}
    return preds, checks


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out = root / "reports/FD001/corrected_official_test"
    pred_files = {"LSTM": "lstm_predictions.csv", "XGBoost": "xgboost_predictions.csv",
                  "TCN baseline": "tcn_baseline_predictions.csv", "TCN selected": "tcn_selected_predictions.csv"}
    new_outputs = [out / name for name in list(pred_files.values()) + ["metrics.json", "model_comparison.csv",
                                                                      "prediction_differences.csv", "corrected_evaluation_report.md"]]
    existing = [str(p) for p in new_outputs if p.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite corrected evaluation outputs: {existing}")

    # Complete all input verification before reading RUL_FD001.txt.
    pre = joblib.load(root / "data/processed/fd001_preprocessor.joblib")
    metadata = json.loads((out / "corrected_preprocessing_metadata.json").read_text(encoding="utf-8"))
    x = np.load(out / "corrected_test_sequences.npy", allow_pickle=False)
    ids = np.load(out / "corrected_test_engine_ids.npy", allow_pickle=False)
    raw_ids = np.sort(read_raw(root / "data/raw/test_FD001.txt").engine_id.unique()).astype(np.int64)
    preflight = {
        "model_feature_order_matches_generator": metadata["model_input_feature_order"] == list(FEATURES),
        "model_feature_order_matches_saved_xai_sequence_metadata": metadata["model_input_feature_order"] == json.loads((root / "reports/explainability/FD001/dataset_metadata.json").read_text())["raw_feature_order"],
        "scaler_order_matches_fitted_names": metadata["scaler_input_order_used_for_test"] == list(pre["scaler"].feature_names_in_),
        "scaler_was_not_refit": metadata["scaler_was_refit"] is False,
        "shape_ok": x.shape == (100, 30, 18), "finite": bool(np.isfinite(x).all()),
        "ids_match_raw_sorted_ids": bool(np.array_equal(ids, raw_ids)),
        "ids_are_1_to_100": bool(np.array_equal(ids, np.arange(1, 101))),
        "train_validation_sequence_mapping_confirmed": all(v["last_timestep_exactly_matches_named_csv_columns"] for v in metadata["saved_train_validation_sequence_checks"].values()),
        "labels_not_read_during_preflight": True,
    }
    if not all(preflight.values()):
        raise ValueError(f"Corrected input preflight failed: {preflight}")

    # Official RUL labels are first opened after the corrected-input preflight above.
    actual = np.loadtxt(root / "data/raw/RUL_FD001.txt", dtype=np.float64).reshape(-1)
    if len(actual) != len(ids) or not np.isfinite(actual).all():
        raise ValueError("Official FD001 label count/values do not match corrected test engines")
    predictions, model_checks = predict_all(root, x)
    if any(len(p) != len(actual) or not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("Non-finite or incorrectly sized corrected predictions")

    out.mkdir(parents=True, exist_ok=True)
    corrected_metrics, old_metrics, comparisons = {}, {}, []
    old_frames = {}
    for name, filename in pred_files.items():
        frame = pd.DataFrame({"engine_id": ids, "actual_rul": actual,
                              "predicted_rul": predictions[name],
                              "residual": predictions[name] - actual})
        frame.to_csv(out / filename, index=False)
        corrected_metrics[name] = metrics(actual, frame.predicted_rul.to_numpy(dtype=np.float64))
        old = pd.read_csv(root / MODELS[name]["old_predictions"])
        if not np.array_equal(old.engine_id.to_numpy(), ids):
            raise ValueError(f"Existing {name} prediction IDs do not match corrected IDs")
        if not np.array_equal(old.actual_rul.to_numpy(dtype=np.float64), actual):
            raise ValueError(f"Existing {name} prediction labels differ from loaded official labels")
        old_frames[name] = old
        old_saved = json.loads((root / MODELS[name]["old_metrics"]).read_text(encoding="utf-8"))
        old_metrics[name] = old_saved
        new_m = corrected_metrics[name]
        for metric in ("mae", "rmse", "r2", "nasa_phm_score"):
            old_value, new_value = float(old_saved[metric]), float(new_m[metric])
            comparisons.append({"model": name, "metric": metric, "original_mismapped": old_value,
                                "corrected": new_value, "corrected_minus_original": new_value - old_value,
                                "relative_change_percent_denominator_abs_original":
                                    (new_value - old_value) / abs(old_value) * 100 if old_value != 0 else None})

    diff = pd.DataFrame({"engine_id": ids, "actual_rul": actual})
    for name in pred_files:
        slug = name.lower().replace(" ", "_")
        diff[f"{slug}_original_mismapped_prediction"] = old_frames[name].predicted_rul.to_numpy(dtype=np.float64)
        diff[f"{slug}_corrected_prediction"] = predictions[name]
        diff[f"{slug}_corrected_minus_original"] = predictions[name] - old_frames[name].predicted_rul.to_numpy(dtype=np.float64)
    diff.to_csv(out / "prediction_differences.csv", index=False)
    comparison_df = pd.DataFrame(comparisons)
    comparison_df.to_csv(out / "model_comparison.csv", index=False)

    directions = {"mae": False, "rmse": False, "r2": True, "nasa_phm_score": False}
    ranking = {}
    for metric, higher_better in directions.items():
        key = lambda n: old_metrics[n][metric]
        old_order = sorted(pred_files, key=key, reverse=higher_better)
        new_order = sorted(pred_files, key=lambda n: corrected_metrics[n][metric], reverse=higher_better)
        ranking[metric] = {"original_order": old_order, "corrected_order": new_order,
                           "order_changed": old_order != new_order}

    final_hashes = {name: __import__("hashlib").sha256((root / details["checkpoint"]).read_bytes()).hexdigest()
                    for name, details in model_checks.items()}
    for name, digest in final_hashes.items():
        model_checks[name]["checkpoint_unchanged_during_evaluation"] = digest == model_checks[name]["checkpoint_sha256_before"]
    payload = {"dataset": "FD001", "split": "corrected_official_test", "engine_count": len(ids),
               "labels_uncapped": True, "predictions_clipped": False, "preflight": preflight,
               "corrected_metrics": corrected_metrics, "original_mismapped_metrics": old_metrics,
               "metric_comparison": comparisons, "ranking_by_metric": ranking,
               "model_checkpoint_checks": model_checks,
               "prediction_reproducibility": {n: model_checks[n]["repeat_predictions_identical"] for n in model_checks},
               "interpretation": "The original metrics were computed from predictions using mismapped official-test channels; they are preserved and compared here. Corrected metrics use channel-aligned inputs."}
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = ["# FD001 corrected official-test evaluation", "",
             "Existing checkpoints were evaluated without retraining. Corrected test sequences were built with the fitted scaler in its original fitted feature order, then reassembled into the exact saved training-sequence channel order. The official RUL labels were loaded only after input preflight passed. Labels were not capped and predictions were not clipped.", "",
             "## Results and old-to-corrected comparison", "",
             "Original values are from the preserved official-test metrics and used the previously identified mismapped test inputs.", "",
             "| Model | Metric | Original (mismapped inputs) | Corrected | Corrected − original | Relative change (%) |", "|---|---|---:|---:|---:|---:|"]
    for row in comparisons:
        rel = "n/a" if row["relative_change_percent_denominator_abs_original"] is None else f"{row['relative_change_percent_denominator_abs_original']:+.2f}%"
        lines.append(f"| {row['model']} | {row['metric']} | {row['original_mismapped']:.6f} | {row['corrected']:.6f} | {row['corrected_minus_original']:+.6f} | {rel} |")
    lines += ["", "## Rankings", "", "| Metric | Original ranking | Corrected ranking | Changed? |", "|---|---|---|---|"]
    for metric, data in ranking.items():
        lines.append(f"| {metric} | {' > '.join(data['original_order']) if metric == 'r2' else ' < '.join(data['original_order'])} | {' > '.join(data['corrected_order']) if metric == 'r2' else ' < '.join(data['corrected_order'])} | {data['order_changed']} |")
    lines += ["", "## Feature mapping and verification", "",
              f"Model input order: `{', '.join(FEATURES)}`.",
              f"Scaler fit/transform order: `{', '.join(pre['feature_columns'])}`. The scaler receives that exact order; named transformed columns are then selected/reassembled for model channels. Raw `sensor_10`, which was not a scaler fit feature, is inserted by name at model channel 10. `sensor_20` is scaled as part of the scaler input but omitted from the model sequence, matching training.",
              "The corrected arrays have shape `(100, 30, 18)`, IDs match sorted raw test IDs, and all values are finite. Saved train and validation arrays were verified against the sequence generator’s named-column output. Checkpoint predictions repeated exactly, checkpoint hashes were unchanged, and XGBoost used the original six-block temporal feature extractor.", "",
              "## Explainability implications", "",
              "Existing FD001 Integrated Gradients explanations and XGBoost TreeSHAP explanations use validation arrays and the correct training sequence feature order. Their feature names do not need correction or regeneration for those validation explanations. They do not explain the prior mismapped official-test pipeline. No XAI artifact was changed. Any future explanation of corrected official-test predictions should be created separately using the corrected test arrays.", "",
              "## Limitations and interpretation", "",
              "The original prediction files and metrics remain unchanged and are labeled as results from the mismapped test inputs. The corrected results address input-channel alignment only; no retraining, tuning, calibration, or architecture change occurred. The metrics quantify this corrected evaluation path and do not establish whether the training feature list itself is the ideal canonical sensor set.", "",
              "## Exact commands", "", "Run from project root:", "",
              "```powershell", ".\\.venv\\Scripts\\python.exe -m src.training.prepare_fd001_corrected_test",
              ".\\.venv\\Scripts\\python.exe -m src.training.evaluate_fd001_corrected_test", "```", ""]
    (out / "corrected_evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output_dir": str(out), "corrected_metrics": corrected_metrics,
                      "ranking_by_metric": ranking, "all_reproducible": all(v["repeat_predictions_identical"] for v in model_checks.values()),
                      "all_checkpoints_unchanged": all(v["checkpoint_unchanged_during_evaluation"] for v in model_checks.values())}, indent=2))


if __name__ == "__main__":
    main()
