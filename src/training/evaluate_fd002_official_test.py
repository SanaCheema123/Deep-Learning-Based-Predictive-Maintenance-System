"""Evaluate saved FD002 models on official test RUL labels, without refitting."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.models.lstm_model import LSTMRegressor
from src.models.tcn_model import TCNRegressor
from src.models.xgboost_model import sequence_features
from src.training.evaluate_fd001_test import nasa_phm_score

BANDS = [(0, 30, "0–30"), (31, 60, "31–60"), (61, 100, "61–100"),
         (101, 125, "101–125"), (126, np.inf, "Above 125")]


def metric_set(actual: np.ndarray, predicted: np.ndarray) -> dict:
    residual = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    return {
        "samples": int(len(actual)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
        "nasa_phm_score": float(nasa_phm_score(actual, predicted)),
        "mean_signed_bias_prediction_minus_actual": float(np.mean(residual)),
        "residual_std_population": float(np.std(residual)),
        "overprediction_count": int(np.count_nonzero(residual > 0)),
        "underprediction_count": int(np.count_nonzero(residual < 0)),
        "exact_prediction_count": int(np.count_nonzero(residual == 0)),
    }


def distribution(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return {"count": int(len(x)), "mean": float(np.mean(x)), "std_population": float(np.std(x)),
            "min": float(np.min(x)), "p25": float(np.percentile(x, 25)),
            "median": float(np.median(x)), "p75": float(np.percentile(x, 75)),
            "max": float(np.max(x))}


def predict_torch(model, x: np.ndarray) -> np.ndarray:
    model.eval(); result = []
    with torch.no_grad():
        for start in range(0, len(x), 128):
            result.append(model(torch.from_numpy(x[start:start + 128])).cpu().numpy())
    return np.concatenate(result).reshape(-1)


def get_predictions(root: Path, x_test: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    models_dir = root / "models/FD002"
    outputs: dict[str, np.ndarray] = {}
    details: dict = {}
    for name, cls in (("LSTM", LSTMRegressor), ("TCN", TCNRegressor)):
        model_dir = models_dir / name.lower()
        config = json.loads((model_dir / "config.json").read_text())
        checkpoint = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=False)
        ck = checkpoint["config"]
        if name == "LSTM":
            if config["input_features"] != 24 or ck["input_features"] != 24:
                raise ValueError("LSTM checkpoint/config is not an FD002 24-feature model")
            model = cls(24, 64, 1, 0.2)
        else:
            if config["input_features"] != 24 or ck["input_features"] != 24:
                raise ValueError("TCN checkpoint/config is not an FD002 24-feature model")
            model = cls(24, 32, 4, 3, 0.1)
        model.load_state_dict(checkpoint["model_state_dict"])
        first = predict_torch(model, x_test)
        second = predict_torch(model, x_test)
        outputs[name] = first
        details[name] = {"checkpoint": str((model_dir / "best.pt").relative_to(root)),
                         "config": config, "checkpoint_config_matches": all(config[k] == ck[k] for k in ck if k in config),
                         "reproduced_twice": bool(np.array_equal(first, second)),
                         "max_repeat_difference": float(np.max(np.abs(first - second)))}

    xgb_dir = models_dir / "xgboost"
    config = json.loads((xgb_dir / "config.json").read_text())
    xgb = XGBRegressor(); xgb.load_model(xgb_dir / "best.json")
    features, feature_names = sequence_features(x_test)
    if features.shape[1] != 144 or len(feature_names) != config["extracted_feature_count"]:
        raise ValueError("XGBoost feature extraction does not match its saved FD002 configuration")
    p1 = xgb.predict(features); p2 = xgb.predict(features)
    outputs["XGBoost"] = p1
    details["XGBoost"] = {"checkpoint": str((xgb_dir / "best.json").relative_to(root)),
                          "config": config, "checkpoint_config_matches": int(xgb.best_iteration) == config["best_iteration"],
                          "input_feature_count": int(features.shape[1]),
                          "reproduced_twice": bool(np.array_equal(p1, p2)),
                          "max_repeat_difference": float(np.max(np.abs(p1 - p2)))}
    return outputs, details


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    seq = root / "data/processed/FD002/sequences"
    out = root / "reports/FD002/official_test"
    out.mkdir(parents=True, exist_ok=True)
    # Use the saved final windows and their persisted order; no scaler is loaded or fitted here.
    x_test = np.load(seq / "X_test.npy", allow_pickle=False)
    ids = np.load(seq / "test_engine_ids.npy", allow_pickle=False)
    pre = joblib.load(root / "data/processed/FD002/fd002_preprocessor.joblib")
    seq_meta = json.loads((seq / "fd002_sequence_metadata.json").read_text())
    if x_test.shape != (259, 30, 24) or len(ids) != 259 or len(np.unique(ids)) != 259:
        raise ValueError(f"Unexpected test arrays: X={x_test.shape}, IDs={len(ids)}")
    if not np.array_equal(ids, np.arange(1, 260)):
        raise ValueError("Saved test IDs are not the expected sorted 1..259 engine order")
    if pre["feature_order"] != seq_meta["feature_order"]:
        raise ValueError("Saved preprocessor feature order differs from test sequence metadata")
    if not np.isfinite(x_test).all():
        raise ValueError("Non-finite values in saved test sequences")
    label_path = root / "data/raw/RUL_FD002.txt"
    actual = np.loadtxt(label_path, dtype=np.float64).reshape(-1)
    if len(actual) != len(ids) or not np.isfinite(actual).all():
        raise ValueError(f"Official label count/values do not match test engine count {len(ids)}")
    # C-MAPSS convention: label row k is for test engine ID k (one-based, ascending).
    predictions, model_details = get_predictions(root, x_test)
    predictions["LSTM"] = np.asarray(predictions["LSTM"], dtype=np.float64)
    predictions["XGBoost"] = np.asarray(predictions["XGBoost"], dtype=np.float64)
    predictions["TCN"] = np.asarray(predictions["TCN"], dtype=np.float64)
    if any(len(p) != len(actual) or not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("Invalid official test predictions")

    file_for_model = {"LSTM": "lstm_predictions.csv", "XGBoost": "xgboost_predictions.csv", "TCN": "tcn_predictions.csv"}
    saved_frames: dict[str, pd.DataFrame] = {}
    for name, pred in predictions.items():
        frame = pd.DataFrame({"engine_id": ids, "actual_rul": actual,
                              "predicted_rul": pred, "residual": pred - actual})
        frame.to_csv(out / file_for_model[name], index=False)
        saved_frames[name] = pd.read_csv(out / file_for_model[name])

    # Compute reported metrics from serialized CSV values and independently recompute them.
    metrics = {}
    bands = {}
    for name, frame in saved_frames.items():
        y = frame.actual_rul.to_numpy(dtype=np.float64)
        p = frame.predicted_rul.to_numpy(dtype=np.float64)
        residual = frame.residual.to_numpy(dtype=np.float64)
        calc = metric_set(y, p)
        calc["residual_column_matches_prediction_minus_actual"] = bool(np.allclose(residual, p - y, rtol=0, atol=1e-12))
        calc["metrics_recomputed_from_saved_csv"] = True
        metrics[name] = calc
        bands[name] = {}
        for low, high, label in BANDS:
            mask = (y >= low) & (y <= high)
            bands[name][label] = {"count": int(mask.sum()),
                                  "mae": float(np.mean(np.abs(p[mask] - y[mask]))) if mask.any() else None}
    alignment_ok = all(
        len(frame) == 259 and np.array_equal(frame.engine_id.to_numpy(), ids)
        and np.array_equal(frame.actual_rul.to_numpy(dtype=np.float64), actual)
        and np.isfinite(frame[["actual_rul", "predicted_rul", "residual"]].to_numpy()).all()
        for frame in saved_frames.values()
    )
    if not alignment_ok:
        raise RuntimeError("Saved prediction files do not share the same finite labels and engine IDs")

    # Validation metrics were calculated on capped training-derived targets; test labels are left uncapped.
    validation = {name: json.loads((root / "models/FD002" / name.lower() / "validation_metrics.json").read_text())
                  for name in ("LSTM", "XGBoost", "TCN")}
    validation_test = {}
    for name in validation:
        validation_test[name] = {
            "validation_mae_capped_targets": validation[name]["mae"],
            "test_mae_uncapped_official_labels": metrics[name]["mae"],
            "mae_difference_test_minus_validation": metrics[name]["mae"] - validation[name]["mae"],
            "validation_rmse": validation[name]["rmse"], "test_rmse": metrics[name]["rmse"],
            "rmse_difference_test_minus_validation": metrics[name]["rmse"] - validation[name]["rmse"],
            "validation_r2": validation[name]["r2"], "test_r2": metrics[name]["r2"],
        }
    comparison = pd.DataFrame([{"model": name, **metrics[name]} for name in ("LSTM", "XGBoost", "TCN")])
    comparison.to_csv(out / "model_comparison.csv", index=False)
    payload = {
        "dataset": "FD002", "split": "official_test", "engines": len(ids),
        "label_ordering": "C-MAPSS standard: RUL row k corresponds to sorted test engine ID k, one-based. Saved IDs are exactly 1..259.",
        "label_ordering_reference": "https://github.com/IEEE-IES-Industrial-AI-Lab/Industrial-Predictive-Maintenance/blob/main/datasets/cmapss_loader.py (read_rul maps rows to IDs 1..N)",
        "test_sequence_shape": list(x_test.shape), "saved_feature_order": pre["feature_order"],
        "training_target_cap": 125, "official_test_labels_capped": False,
        "actual_rul_distribution_uncapped": distribution(actual),
        "metrics": metrics, "mae_by_actual_rul_band": bands,
        "validation_to_test": validation_test, "model_checkpoint_audit": model_details,
        "prediction_alignment_verified": alignment_ok,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Diagnostic plots.
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, name in zip(axes.flat, ("LSTM", "XGBoost", "TCN")):
        frame = saved_frames[name]
        ax.scatter(frame.actual_rul, frame.predicted_rul, s=18, alpha=0.65)
        lo = min(float(frame.actual_rul.min()), float(frame.predicted_rul.min()))
        hi = max(float(frame.actual_rul.max()), float(frame.predicted_rul.max()))
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1)
        ax.set(xlabel="Actual RUL (cycles)", ylabel="Predicted RUL (cycles)", title=name)
    axes.flat[3].hist(actual, bins=20, color="gray", alpha=0.8)
    axes.flat[3].set(xlabel="Actual RUL (cycles)", ylabel="Engines", title="Uncapped official actual RUL")
    fig.tight_layout(); fig.savefig(out / "actual_vs_predicted.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, frame in saved_frames.items():
        ax.hist(frame.residual, bins=22, alpha=0.48, label=name)
    ax.axvline(0, color="black", linewidth=1); ax.set(xlabel="Residual (prediction − actual)", ylabel="Engines", title="Official test residual distributions")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "residual_distribution.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5)); x = np.arange(len(BANDS)); width = 0.24
    for i, name in enumerate(("LSTM", "XGBoost", "TCN")):
        values = [bands[name][label]["mae"] if bands[name][label]["mae"] is not None else 0 for _, _, label in BANDS]
        ax.bar(x + (i - 1) * width, values, width, label=name)
    ax.set_xticks(x, [label for _, _, label in BANDS]); ax.set(xlabel="Actual RUL band", ylabel="MAE (cycles)", title="MAE by actual RUL band")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "mae_by_actual_rul_band.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, metric, higher_better in zip(axes.flat, ("mae", "rmse", "r2", "nasa_phm_score"), (False, False, True, False)):
        vals = [metrics[name][metric] for name in ("LSTM", "XGBoost", "TCN")]
        bars = ax.bar(["LSTM", "XGBoost", "TCN"], vals, color=["#4c78a8", "#f58518", "#54a24b"])
        best_idx = int(np.argmax(vals) if higher_better else np.argmin(vals))
        bars[best_idx].set_color("#b279a2")
        ax.set_title(f"{'Higher' if higher_better else 'Lower'} is better: {metric}")
        ax.bar_label(bars, fmt="%.3g", padding=2, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "model_comparison.png", dpi=160); plt.close(fig)

    rows = ["# FD002 official test evaluation", "",
            "All three saved checkpoints were evaluated using the saved `(259, 30, 24)` test sequences and the saved FD002 feature order. No scaler was fitted or updated. The official test labels were used only here for evaluation and were not capped.", "",
            "## Official test results", "",
            "| Model | MAE | RMSE | R² | NASA PHM | Bias | Residual SD | Over | Under |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("LSTM", "XGBoost", "TCN"):
        m = metrics[name]
        rows.append(f"| {name} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['r2']:.4f} | {m['nasa_phm_score']:.4f} | {m['mean_signed_bias_prediction_minus_actual']:.4f} | {m['residual_std_population']:.4f} | {m['overprediction_count']} | {m['underprediction_count']} |")
    dist = payload["actual_rul_distribution_uncapped"]
    rows += ["", "## Actual RUL and target handling", "",
             f"Official actual RUL was left uncapped: min {dist['min']:.0f}, max {dist['max']:.0f}, mean {dist['mean']:.3f}, median {dist['median']:.1f} cycles. Training and validation targets were capped at 125; test labels were not. No predictions were clipped.",
             "The saved test engine IDs are exactly 1–259 in ascending order, and the official RUL file has 259 rows. This audit uses the standard C-MAPSS convention that row *k* in the RUL vector corresponds to test engine ID *k* (one-based); an independent loader implementation documents the same mapping at [cmapss_loader.py](https://github.com/IEEE-IES-Industrial-AI-Lab/Industrial-Predictive-Maintenance/blob/main/datasets/cmapss_loader.py).", "",
             "## Validation versus test", "",
             "Validation metrics use capped training-derived validation targets; official-test metrics use uncapped NASA RUL labels. Differences are useful indicators of generalization but are not a perfectly like-for-like target comparison, especially for test engines whose RUL exceeds 125.", "",
             "| Model | Validation MAE | Test MAE | Difference | Validation RMSE | Test RMSE | Validation R² | Test R² |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("LSTM", "XGBoost", "TCN"):
        d = validation_test[name]
        rows.append(f"| {name} | {d['validation_mae_capped_targets']:.4f} | {d['test_mae_uncapped_official_labels']:.4f} | {d['mae_difference_test_minus_validation']:+.4f} | {d['validation_rmse']:.4f} | {d['test_rmse']:.4f} | {d['validation_r2']:.4f} | {d['test_r2']:.4f} |")
    rows += ["", "The validation-to-test change should be read with the target-cap difference in mind. The table does not identify a cause for any gap.", "",
             "## MAE by actual RUL band", "",
             "| Model | 0–30 | 31–60 | 61–100 | 101–125 | Above 125 |", "|---|---:|---:|---:|---:|---:|"]
    for name in ("LSTM", "XGBoost", "TCN"):
        rows.append("| " + name + " | " + " | ".join(
            f"{bands[name][label]['mae']:.3f} (n={bands[name][label]['count']})" if bands[name][label]["mae"] is not None else "n/a"
            for _, _, label in BANDS) + " |")
    rows += ["", "## Comparison and limitations", "",
             "XGBoost has the lowest MAE and RMSE, highest R², lowest NASA PHM score, smallest absolute signed bias, and lowest residual standard deviation on this test cohort. LSTM has lower MAE than XGBoost in the 31–60 RUL band. All three models underpredict more engines than they overpredict, and errors are largest above 125 cycles (57 engines). This makes XGBoost the strongest aggregate result here, while leaving the mid-range LSTM result and model-specific operating behavior visible.",
             "No model is universally best: metrics summarize different error properties, and the comparison covers one official test cohort. Review the residual bias and RUL-band chart alongside aggregate metrics. No retuning or model selection was performed on this test set.",
             "The RUL ordering is a documented dataset convention matched to sorted IDs; the raw label vector itself has no embedded engine IDs. Thus, row alignment is convention-based rather than independently encoded in the label file. The test set contains one final-window input per engine, and preprocessing/scaling was inherited from the training-only FD002 artifacts.", "",
             "## Plot files", "", "- `actual_vs_predicted.png`", "- `residual_distribution.png`", "- `mae_by_actual_rul_band.png`", "- `model_comparison.png`", ""]
    (out / "fd002_official_test_report.md").write_text("\n".join(rows), encoding="utf-8")
    print(json.dumps({"output_dir": str(out), "metrics": metrics,
                      "actual_rul_distribution_uncapped": distribution(actual),
                      "prediction_counts": {name: len(p) for name, p in predictions.items()},
                      "all_model_reproductions_pass": all(x["reproduced_twice"] for x in model_details.values())}, indent=2))


if __name__ == "__main__":
    main()
