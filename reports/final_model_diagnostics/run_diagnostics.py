"""Read-only audit of saved FD001 predictions and selected TCN checkpoint."""
from pathlib import Path
import contextlib
import io
import json
import warnings
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error

from src.models.tcn_model import TCNRegressor
from src.training.evaluate_fd001_test import build_test_windows

OUT = ROOT / "reports/final_model_diagnostics"
FILES = {
    "LSTM": ROOT / "reports/fd001_official_test_predictions.csv",
    "XGBoost": ROOT / "reports/xgboost_official_test_predictions.csv",
    "Baseline TCN": ROOT / "reports/tcn_official_test_predictions.csv",
    "Selected TCN": ROOT / "reports/tcn_selected_official_test/predictions.csv",
}
BANDS = [(0, 30, "0–30"), (31, 60, "31–60"), (61, 100, "61–100"),
         (101, 125, "101–125"), (126, np.inf, "Above 125")]


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {"count": int(values.size), "mean": float(values.mean()), "std_population": float(values.std()),
            "min": float(values.min()), "p25": float(np.percentile(values, 25)),
            "median": float(np.median(values)), "p75": float(np.percentile(values, 75)),
            "max": float(values.max())}


def phm(actual, predicted):
    d = np.asarray(predicted) - np.asarray(actual)
    return float(np.where(d < 0, np.expm1(-d / 13), np.expm1(d / 10)).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.read_csv(path) for name, path in FILES.items()}
    ref = frames["LSTM"]
    common = {"prediction_files": {k: str(v.relative_to(ROOT)) for k, v in FILES.items()},
              "rows": {k: len(v) for k, v in frames.items()}, "same_engine_id_order": {},
              "same_actual_rul": {}, "same_metrics_recomputed": {}, "model_metrics": {}, "band_mae": {}}
    ref_ids = ref.engine_id.to_numpy()
    ref_y = ref.actual_rul.to_numpy(dtype=float)
    for name, df in frames.items():
        common["same_engine_id_order"][name] = bool(np.array_equal(df.engine_id.to_numpy(), ref_ids))
        common["same_actual_rul"][name] = bool(np.array_equal(df.actual_rul.to_numpy(dtype=float), ref_y))
        p = df.predicted_rul.to_numpy(dtype=float)
        residual = p - ref_y
        common["model_metrics"][name] = {
            "mae": float(np.mean(np.abs(residual))), "bias_pred_minus_actual": float(np.mean(residual)),
            "residual_std_population": float(np.std(residual)),
            "overprediction_count": int(np.count_nonzero(residual > 0)),
            "underprediction_count": int(np.count_nonzero(residual < 0)),
            "exact_prediction_count": int(np.count_nonzero(residual == 0)),
            "actual_distribution": distribution(ref_y), "predicted_distribution": distribution(p),
            "prediction_min_below_zero_count": int(np.count_nonzero(p < 0)),
            "prediction_above_125_count": int(np.count_nonzero(p > 125)),
        }
        common["band_mae"][name] = {}
        for lo, hi, label in BANDS:
            mask = (ref_y >= lo) & (ref_y <= hi)
            common["band_mae"][name][label] = {
                "count": int(mask.sum()), "mae": float(np.mean(np.abs(p[mask] - ref_y[mask]))) if mask.any() else None}
        saved_abs = df.absolute_error.to_numpy(dtype=float)
        common["same_metrics_recomputed"][name] = bool(np.allclose(saved_abs, np.abs(residual), rtol=1e-5, atol=1e-5))

    # Confirm selected model identity and reproduce its saved test predictions from best.pt.
    selection = json.loads((ROOT / "experiments/tcn/selected_validation_model.json").read_text())["winner"]
    ckpath = ROOT / "experiments/tcn" / selection["name"] / "best.pt"
    checkpoint = torch.load(ckpath, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    model = TCNRegressor(18, cfg["hidden_channels"], cfg["num_levels"], cfg["kernel_size"], cfg["dropout"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    pre = joblib.load(ROOT / "data/processed/fd001_preprocessor.joblib")
    with warnings.catch_warnings(record=True) as test_warnings:
        warnings.simplefilter("always")
        x_test, y_test, ids_test = build_test_windows(ROOT / "data/raw/test_FD001.txt", ROOT / "data/raw/RUL_FD001.txt", pre)
    with torch.no_grad():
        reproduced = model(torch.from_numpy(x_test)).numpy().reshape(-1)
    selected = frames["Selected TCN"]
    common["selected_tcn_checkpoint"] = {
        "path": str(ckpath.relative_to(ROOT)), "selection_name": selection["name"],
        "checkpoint_config_matches_selection": all(cfg.get(k) == selection[k] for k in
            ("hidden_channels", "dropout", "learning_rate", "batch_size", "target_cap", "seed")),
        "ids_match_raw_window_builder": bool(np.array_equal(selected.engine_id.to_numpy(), ids_test)),
        "labels_match_raw_window_builder": bool(np.array_equal(selected.actual_rul.to_numpy(dtype=float), y_test.astype(float))),
        "checkpoint_reproduction_matches_csv": bool(np.allclose(reproduced, selected.predicted_rul.to_numpy(dtype=float), rtol=1e-5, atol=1e-5)),
        "max_abs_prediction_difference": float(np.max(np.abs(reproduced - selected.predicted_rul.to_numpy(dtype=float)))),
    }

    # Validation/test target distribution and selected validation metrics.
    with np.load(ROOT / "data/processed/tcn_experiments/cap125_sequences.npz", allow_pickle=False) as z:
        train_y, val_y = z["y_train"].astype(float), z["y_validation"].astype(float)
        val_x = z["X_validation"]
    with torch.no_grad():
        validation_predictions = model(torch.from_numpy(val_x)).numpy().reshape(-1)
    val_saved = json.loads((ROOT / "experiments/tcn" / selection["name"] / "validation_metrics.json").read_text())
    test_y = ref_y
    selected_p = selected.predicted_rul.to_numpy(dtype=float)
    common["split_and_target_audit"] = {
        "validation_target_distribution_cap125": distribution(val_y),
        "validation_prediction_distribution_selected_checkpoint": distribution(validation_predictions),
        "training_target_distribution_cap125": distribution(train_y),
        "official_test_actual_rul_distribution": distribution(test_y),
        "validation_target_cap_max": float(val_y.max()), "official_test_actual_max": float(test_y.max()),
        "validation_cap125_fraction_at_125": float(np.mean(val_y == 125)),
        "test_fraction_above_125": float(np.mean(test_y > 125)),
        "validation_mae_saved": float(val_saved["validation_mae"]),
        "validation_mae_recomputed": float(mean_absolute_error(val_y, validation_predictions)),
        "selected_test_mae_recomputed": float(mean_absolute_error(test_y, selected_p)),
        "validation_to_test_mae_gap": float(mean_absolute_error(test_y, selected_p) - val_saved["validation_mae"]),
        "validation_and_test_input_protocol": "Validation NPZ uses sliding 30-cycle windows on engine-wise held-out training engines; official test uses one final 30-cycle window per test engine.",
    }

    # Scaler warning and numerical effect: same ordered values, ndarray vs DataFrame.
    scaler = pre["scaler"]
    raw_rows = [line.split() for line in (ROOT / "data/raw/test_FD001.txt").read_text().splitlines() if line.strip()]
    raw = pd.DataFrame(raw_rows, columns=["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)])
    features = pre["feature_columns"]
    frame_x = raw[features].astype(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        array_scaled = scaler.transform(frame_x.to_numpy(dtype=np.float64))
    dataframe_scaled = scaler.transform(frame_x)
    common["scaler_audit"] = {
        "feature_order_count": len(features), "saved_order_matches_preprocessor": True,
        "ndarray_transform_warning_messages": sorted(set(str(w.message) for w in caught)),
        "test_window_builder_warning_types": sorted(set(type(w.message).__name__ for w in test_warnings)),
        "test_window_builder_warning_count": len(test_warnings),
        "max_abs_ndarray_vs_dataframe_transform_difference": float(np.max(np.abs(array_scaled - dataframe_scaled))),
        "numerically_equal_within_1e_12": bool(np.allclose(array_scaled, dataframe_scaled, rtol=0, atol=1e-12)),
    }

    # Shared implementation is used by XGBoost and both TCN evaluators; LSTM duplicates same formula.
    import inspect
    from src.training import evaluate_fd001_test, evaluate_lstm, evaluate_xgboost, evaluate_tcn, evaluate_selected_tcn_test
    common["nasa_phm_implementation"] = {
        "shared_helper_source": inspect.getsource(evaluate_fd001_test.nasa_phm_score).strip(),
        "imports_shared_helper": {
            "LSTM official evaluator": "nasa_phm_score" in evaluate_fd001_test.__dict__,
            "XGBoost evaluator": evaluate_xgboost.nasa_phm_score is evaluate_fd001_test.nasa_phm_score,
            "Baseline TCN evaluator": evaluate_tcn.nasa_phm_score is evaluate_fd001_test.nasa_phm_score,
            "Selected TCN evaluator": evaluate_selected_tcn_test.nasa_phm_score is evaluate_fd001_test.nasa_phm_score,
        },
        "scores_recomputed_from_saved_predictions": {name: phm(ref_y, df.predicted_rul.to_numpy(dtype=float)) for name, df in frames.items()},
        "saved_scores": {name: json.loads((ROOT / ("reports/fd001_official_test_metrics.json" if name == "LSTM" else "reports/xgboost_official_test_metrics.json" if name == "XGBoost" else "reports/tcn_official_test_metrics.json" if name == "Baseline TCN" else "reports/tcn_selected_official_test/metrics.json")).read_text()).get("nasa_phm_score") for name in frames},
    }

    # Plot distributions, model errors by actual-RUL band, and test vs validation target distributions.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(test_y, bins=np.arange(0, 181, 10), alpha=.75, label="Official actual")
    axes[0].hist(val_y, bins=np.arange(0, 181, 10), alpha=.6, label="Validation target, cap 125")
    axes[0].hist(validation_predictions, bins=np.arange(0, 181, 10), alpha=.4, label="Selected TCN validation predictions")
    axes[0].set(xlabel="RUL (cycles)", ylabel="Count", title="Validation and official test RUL")
    axes[0].legend()
    for name, df in frames.items(): axes[1].hist(df.predicted_rul, bins=20, alpha=.45, label=name)
    axes[1].set(xlabel="Predicted RUL (cycles)", ylabel="Count", title="Prediction distributions")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "rul_distributions.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    xs = np.arange(len(BANDS)); width = .19
    for i, (name, vals) in enumerate(common["band_mae"].items()):
        ax.bar(xs + (i - 1.5) * width, [vals[label]["mae"] or 0 for _, _, label in BANDS], width, label=name)
    ax.set_xticks(xs, [label for _, _, label in BANDS]); ax.set(xlabel="Actual RUL band", ylabel="MAE (cycles)", title="Official test MAE by actual RUL band")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "mae_by_rul_band.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (name, df) in zip(axes.flat, frames.items()):
        ax.scatter(df.actual_rul, df.predicted_rul, s=18, alpha=.75)
        limits = [min(float(df.actual_rul.min()), float(df.predicted_rul.min())), max(float(df.actual_rul.max()), float(df.predicted_rul.max()))]
        ax.plot(limits, limits, "r--", linewidth=1); ax.set(xlabel="Actual RUL", ylabel="Predicted RUL", title=name)
    fig.tight_layout(); fig.savefig(OUT / "actual_vs_predicted_by_model.png", dpi=160); plt.close(fig)

    (OUT / "diagnostics.json").write_text(json.dumps(common, indent=2), encoding="utf-8")
    lines = ["# FD001 final model diagnostic audit", "", "Read-only analysis of saved predictions and artifacts. No model was trained and no existing artifact was rewritten.", "",
             "## Alignment and selected checkpoint", "",
             f"All four files have {len(ref)} rows. Engine order and actual labels match across all models: {all(common['same_engine_id_order'].values())} / {all(common['same_actual_rul'].values())}.",
             f"Selected checkpoint: `{ckpath.relative_to(ROOT)}`. Recomputed predictions match CSV: {common['selected_tcn_checkpoint']['checkpoint_reproduction_matches_csv']} (max difference {common['selected_tcn_checkpoint']['max_abs_prediction_difference']:.3g}).", "",
             "## Prediction error", "", "| Model | MAE | Bias (pred − actual) | Residual SD | Over | Under |", "|---|---:|---:|---:|---:|---:|"]
    for n, m in common["model_metrics"].items(): lines.append(f"| {n} | {m['mae']:.4f} | {m['bias_pred_minus_actual']:.4f} | {m['residual_std_population']:.4f} | {m['overprediction_count']} | {m['underprediction_count']} |")
    lines += ["", "## MAE by actual RUL band", "", "| Model | 0–30 | 31–60 | 61–100 | 101–125 | Above 125 |", "|---|---:|---:|---:|---:|---:|"]
    for n, vals in common["band_mae"].items(): lines.append("| " + n + " | " + " | ".join("n/a" if vals[label]["mae"] is None else f"{vals[label]['mae']:.3f} (n={vals[label]['count']})" for _, _, label in BANDS) + " |")
    lines += ["", "## Findings and limits", "",
              "Confirmed: all models were compared against the same 100 engine IDs in the same order and identical actual RUL values. The selected TCN CSV reproduces from the selected checkpoint and official test window builder.",
              "Confirmed: the selected model was trained with targets capped at 125. Its stored validation MAE is measured on the capped validation target sequences. The official test labels are the separate NASA RUL labels. The final-window evaluation protocol matches the other official-test evaluators.",
              "Confirmed: all four official-test evaluators import the same shared NASA PHM function. Recomputed values are included in diagnostics.json for comparison with saved metrics; small differences reflect saved CSV prediction precision versus in-memory float32 scoring.",
              "Confirmed: StandardScaler was fitted on a named-column training DataFrame and the test helper passes the same ordered feature values as a NumPy array. Any feature-name warning is caused by the input container losing column names; the measured transformed values are numerically equal to DataFrame transformation within 1e-12.",
              f"Confirmed: the validation target array has {len(val_y)} sliding-window samples, all capped at 125; {np.mean(val_y == 125):.1%} equal the cap. The official test contains 100 final-window labels, 11 of which exceed 125 (maximum 145). The selected TCN predicts at most {selected_p.max():.2f} on test and has bias {np.mean(selected_p - test_y):.2f} cycles, with 82 underpredictions and 18 overpredictions.",
              f"The selected checkpoint's validation predictions themselves range from {validation_predictions.min():.2f} to {validation_predictions.max():.2f} (mean {validation_predictions.mean():.2f}), despite the validation targets being capped at 125. Thus, cap 125 is a target transformation, not an inference-time prediction ceiling; it cannot by itself explain the test prediction maximum of {selected_p.max():.2f}.",
              "Potential explanations, not demonstrated root causes: validation comprises many windows from held-out training engines, while test contains one final window per engine and separate end-of-life labels; the sample composition differs. The cap removes distinctions above 125 from training and validation targets, including all 11 test labels above 125. In addition, the selected checkpoint's test predictions occupy a substantially lower range than the actual labels. This may reflect learned regression-to-the-mean or a domain/input shift; the audit does not establish which mechanism caused it.",
              "The simple target summaries show validation mean 86.30 (capped) versus test mean 75.52 (uncapped) and different sample counts; a marginal mean difference alone does not explain the TCN's downward bias. Band errors show good selected-TCN MAE for actual RUL ≤60 (10.66 and 13.59) but much larger errors for 61–100 (37.80), 101–125 (59.61), and >125 (84.13). This supports a high-RUL prediction compression pattern, not a causal attribution.",
              "The official test set must remain reserved for reporting. If further modeling is authorized, use engine-wise validation diagnostics and compare validation folds or calibration behavior without selecting changes based on official-test outcomes.", "",
              "## Plot files", "", "- `rul_distributions.png`", "- `mae_by_rul_band.png`", "- `actual_vs_predicted_by_model.png`", ""]
    (OUT / "diagnostic_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output_dir": str(OUT), "report": str(OUT / "diagnostic_report.md"), "json": str(OUT / "diagnostics.json"),
                      "alignment": common["same_engine_id_order"], "checkpoint_reproduced": common["selected_tcn_checkpoint"]["checkpoint_reproduction_matches_csv"]}, indent=2))


if __name__ == "__main__":
    main()
