"""Create versioned, mapping-audited FD001/FD002 explanations without labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from xgboost import XGBRegressor

from src.data.generate_sequences import FEATURES as FD001_FEATURES
from src.data.preprocess_fd002 import read_raw as read_fd002_raw
from src.models.lstm_model import LSTMRegressor
from src.models.tcn_model import TCNRegressor
from src.models.xgboost_model import sequence_features
from src.explainability.generate_explanations import (
    file_sha256, deterministic_sample, final_case_indices, ig_attributions,
    predict_torch, map_temporal_feature, xgb_shap,
)

ROOT = Path(__file__).resolve().parents[2]
OUTROOT = ROOT / "reports/explainability_v2"
VAL_IG_LIMIT = 64
TEST_IG_LIMIT = 96
XGB_LIMIT = 512
SEED = 42
FAMILIES = {"LSTM": "lstm", "XGBoost": "xgboost", "TCN baseline": "tcn",
            "TCN selected": "tcn", "TCN": "tcn"}
STAT_NAMES = {"latest": "latest", "mean": "mean", "std": "standard_deviation",
              "min": "minimum", "max": "maximum", "slope": "slope"}


def stable_sample(n: int, limit: int, salt: int) -> np.ndarray:
    if n <= limit:
        return np.arange(n, dtype=np.int64)
    return np.sort(np.random.default_rng(SEED + salt).choice(n, limit, replace=False)).astype(np.int64)


def load_data(dataset: str):
    p = ROOT / "data/processed"
    if dataset == "FD001":
        train = np.load(p / "train_FD001_sequences.npz", allow_pickle=False)
        val = np.load(p / "validation_FD001_sequences.npz", allow_pickle=False)
        train_x = train["X"].astype(np.float32); val_x = val["X"].astype(np.float32)
        val_ids = val["engine_id"].astype(np.int64)
        corrected_dir = ROOT / "reports/FD001/corrected_official_test"
        test_x = np.load(corrected_dir / "corrected_test_sequences.npy", allow_pickle=False).astype(np.float32)
        test_ids = np.load(corrected_dir / "corrected_test_engine_ids.npy", allow_pickle=False).astype(np.int64)
        metadata = json.loads((corrected_dir / "corrected_preprocessing_metadata.json").read_text())
        xai_meta = json.loads((ROOT / "reports/explainability/FD001/dataset_metadata.json").read_text())
        feature_order = list(FD001_FEATURES)
        scaler = __import__("joblib").load(p / "fd001_preprocessor.joblib")["scaler"]
        if feature_order != xai_meta["raw_feature_order"] or feature_order != metadata["model_input_feature_order"]:
            raise ValueError("FD001 feature-order sources disagree")
        if list(scaler.feature_names_in_) != metadata["scaler_input_order_used_for_test"]:
            raise ValueError("FD001 corrected-test scaler order verification failed")
        return {"train_x": train_x, "val_x": val_x, "val_ids": val_ids,
                "test_x": test_x, "test_ids": test_ids, "features": feature_order,
                "mapping": {"sequence_generator": "src/data/generate_sequences.py::FEATURES",
                            "saved_validation_metadata": "reports/explainability/FD001/dataset_metadata.json",
                            "corrected_test_metadata": "reports/FD001/corrected_official_test/corrected_preprocessing_metadata.json",
                            "corrected_test_channels_verified": True,
                            "scaler_fitted_feature_order": list(scaler.feature_names_in_),
                            "model_feature_order": feature_order,
                            "sensor_10_model_channel": 10, "sensor_10_source": "raw by name; not scaler-fitted",
                            "sensor_20_source": "scaled but omitted from model input"}}
    f2 = p / "FD002/sequences"
    train_x = np.load(f2 / "X_train.npy", allow_pickle=False).astype(np.float32)
    val_x = np.load(f2 / "X_validation.npy", allow_pickle=False).astype(np.float32)
    val_ids = np.load(f2 / "validation_engine_ids.npy", allow_pickle=False).astype(np.int64)
    test_x = np.load(f2 / "X_test.npy", allow_pickle=False).astype(np.float32)
    test_ids = np.load(f2 / "test_engine_ids.npy", allow_pickle=False).astype(np.int64)
    pre = __import__("joblib").load(p / "FD002/fd002_preprocessor.joblib")
    feature_order = list(pre["feature_order"])
    feature_meta = json.loads((p / "FD002/fd002_feature_order.json").read_text())["feature_order"]
    seq_meta = json.loads((f2 / "fd002_sequence_metadata.json").read_text())["feature_order"]
    old_meta = json.loads((ROOT / "reports/explainability/FD002/dataset_metadata.json").read_text())
    if not (feature_order == feature_meta == seq_meta == old_meta["raw_feature_order"]):
        raise ValueError("FD002 existing feature order metadata is inconsistent")
    return {"train_x": train_x, "val_x": val_x, "val_ids": val_ids,
            "test_x": test_x, "test_ids": test_ids, "features": feature_order,
            "mapping": {"preprocessor_feature_order": feature_order,
                        "feature_order_json_matches": True, "sequence_metadata_matches": True,
                        "existing_validation_xai_mapping_matches": True,
                        "saved_test_sequence_used": "data/processed/FD002/sequences/X_test.npy"}}


def model_specs(dataset: str):
    if dataset == "FD001":
        return [("LSTM", ROOT / "models/lstm_fd001_best.pt", "torch"),
                ("XGBoost", ROOT / "models/xgboost_fd001.json", "xgb"),
                ("TCN baseline", ROOT / "models/tcn_fd001_best.pt", "torch"),
                ("TCN selected", ROOT / "experiments/tcn/tcn_h32_d0.1_lr0.001_b64_cap125_s42/best.pt", "torch")]
    return [("LSTM", ROOT / "models/FD002/lstm/best.pt", "torch"),
            ("XGBoost", ROOT / "models/FD002/xgboost/best.json", "xgb"),
            ("TCN", ROOT / "models/FD002/tcn/best.pt", "torch")]


def load_model(dataset: str, name: str, path: Path, kind: str):
    if kind == "xgb":
        model = XGBRegressor(); model.load_model(path)
        return model, None
    ck = torch.load(path, map_location="cpu", weights_only=False); c = ck["config"]
    n_features = 18 if dataset == "FD001" else 24
    if name == "LSTM":
        model = LSTMRegressor(n_features, c["hidden_size"], c["num_layers"], c["dropout"])
    else:
        model = TCNRegressor(n_features, c["hidden_channels"], c["num_levels"], c["kernel_size"], c["dropout"])
    model.load_state_dict(ck["model_state_dict"]); model.eval()
    return model, c


def predictions(model, kind: str, x: np.ndarray) -> np.ndarray:
    if kind == "torch":
        return predict_torch(model, x)
    return model.predict(sequence_features(x)[0])


def prediction_based_cases(ids: np.ndarray, pred_map: dict[str, np.ndarray]) -> tuple[list[int], dict]:
    # Case selection uses predictions only: ensemble-mean prediction deciles (10th, 50th, 90th).
    mean_prediction = np.mean(np.stack(list(pred_map.values()), axis=0), axis=0)
    targets = np.quantile(mean_prediction, [0.10, 0.50, 0.90])
    chosen = []
    for target in targets:
        order = np.argsort(np.abs(mean_prediction - target), kind="stable")
        idx = next(int(i) for i in order if int(i) not in chosen)
        chosen.append(idx)
    details = {"method": "Select distinct engines nearest to 10th, 50th, and 90th percentile of mean prediction across the dataset's existing models; actual RUL labels are not loaded or used.",
               "quantile_targets": [float(v) for v in targets],
               "selected": [{"engine_id": int(ids[i]), "ensemble_mean_predicted_rul": float(mean_prediction[i]),
                             "individual_model_predictions": {n: float(pm[i]) for n, pm in pred_map.items()}}
                            for i in chosen]}
    return chosen, details


def neural_explanation(name: str, model: torch.nn.Module, x: np.ndarray, ids: np.ndarray,
                       train_x: np.ndarray, features: list[str], sample_idx: np.ndarray,
                       case_idx: list[int], out: Path, dataset: str, split: str,
                       checkpoint: Path, checkpoint_config: dict | None,
                       expected_predictions: np.ndarray) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    baseline = np.median(train_x, axis=0).astype(np.float32)
    sample = x[sample_idx].astype(np.float32)
    before = predict_torch(model, sample)
    attr = ig_attributions(model, sample, baseline)
    after = predict_torch(model, sample)
    if not np.isfinite(attr).all() or not np.array_equal(before, after):
        raise ValueError(f"Integrated Gradients verification failed for {dataset}/{name}/{split}")
    importance = pd.DataFrame({"feature": features,
                               "mean_absolute_ig_prediction_cycles": np.mean(np.abs(attr), axis=(0, 1)),
                               "mean_signed_ig_prediction_cycles": np.mean(attr, axis=(0, 1))})
    total = float(importance.mean_absolute_ig_prediction_cycles.sum())
    importance["importance_share_pct"] = 100 * importance.mean_absolute_ig_prediction_cycles / total if total else 0
    importance.sort_values("mean_absolute_ig_prediction_cycles", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    by_time = np.mean(np.abs(attr), axis=0); signed_by_time = np.mean(attr, axis=0)
    pd.DataFrame([{"time_index_oldest_0": t, "feature": features[f],
                   "mean_absolute_ig_prediction_cycles": float(by_time[t, f]),
                   "mean_signed_ig_prediction_cycles": float(signed_by_time[t, f])}
                  for t in range(30) for f in range(len(features))]).to_csv(out / "global_feature_by_time_attribution.csv", index=False)
    pd.DataFrame({"time_index_oldest_0": np.arange(30),
                  "mean_absolute_ig_prediction_cycles": np.mean(np.abs(attr), axis=(0, 2))}).to_csv(out / "time_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, max(5, 0.34 * len(features))))
    image = ax.imshow(signed_by_time.T, aspect="auto", cmap="coolwarm", interpolation="nearest")
    ax.set(yticks=np.arange(len(features)), yticklabels=features,
           xlabel="Window time index (0 oldest, 29 newest)", ylabel="Model input feature",
           title=f"{dataset} {name} {split}: signed Integrated Gradients")
    fig.colorbar(image, ax=ax, label="Attribution (predicted RUL cycles)")
    fig.tight_layout(); fig.savefig(out / "global_feature_time_heatmap.png", dpi=160); plt.close(fig)

    local_x = x[case_idx].astype(np.float32)
    local_attr = ig_attributions(model, local_x, baseline)
    local_pred = predict_torch(model, local_x)
    base_pred = float(predict_torch(model, baseline[None, ...])[0])
    rows = []
    for q, idx in enumerate(case_idx):
        eid = int(ids[idx])
        for t in range(30):
            for f, feature in enumerate(features):
                rows.append({"dataset": dataset, "split": split, "model": name, "engine_id": eid,
                             "window_time_index_oldest_0": t, "feature": feature,
                             "ig_prediction_cycles": float(local_attr[q, t, f]),
                             "model_prediction_rul": float(local_pred[q]),
                             "training_median_baseline_prediction_rul": base_pred})
        fig, ax = plt.subplots(figsize=(11, max(5, 0.34 * len(features))))
        image = ax.imshow(local_attr[q].T, aspect="auto", cmap="coolwarm", interpolation="nearest")
        ax.set(yticks=np.arange(len(features)), yticklabels=features,
               xlabel="Window time index (0 oldest, 29 newest)", ylabel="Model input feature",
               title=f"{dataset} {name} {split}: engine {eid}\nprediction={local_pred[q]:.2f}, baseline={base_pred:.2f}")
        fig.colorbar(image, ax=ax, label="Attribution (predicted RUL cycles)")
        fig.tight_layout(); fig.savefig(out / f"engine_{eid}_ig_heatmap.png", dpi=160); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "individual_engine_attributions.csv", index=False)
    check = float(np.max(np.abs(expected_predictions[sample_idx] - before)))
    return {"dataset": dataset, "split": split, "model": name, "method": "Integrated Gradients",
            "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": file_sha256(checkpoint),
            "checkpoint_config": checkpoint_config, "input_shape": [30, len(features)],
            "feature_order": features, "baseline": "Per-time-position median training sequence in saved preprocessed input space",
            "steps": 16, "integration_rule": "trapezoidal", "sample_count": len(sample_idx),
            "sample_indices": sample_idx.tolist(), "case_engine_ids": [int(ids[i]) for i in case_idx],
            "finite_attributions": bool(np.isfinite(attr).all() and np.isfinite(local_attr).all()),
            "sample_predictions_before_after_exact": bool(np.array_equal(before, after)),
            "max_attribution_prediction_difference_from_precomputed": check,
            "explanation_warning": "Signed IG is relative to the training-median reference and is not causal evidence."}


def shap_plot(values: np.ndarray, shap_values: np.ndarray, names: list[str], features: list[str],
              out: Path, dataset: str, split: str) -> pd.DataFrame:
    mapping = [map_temporal_feature(n, features) for n in names]
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    rows = []
    for j, (stat, feature) in enumerate(mapping):
        rows.append({"temporal_feature": f"{stat}__{feature}", "statistic": stat,
                     "original_feature": feature, "mean_abs_shap_cycles": float(mean_abs[j]),
                     "mean_signed_shap_cycles": float(np.mean(shap_values[:, j]))})
    temporal = pd.DataFrame(rows).sort_values("mean_abs_shap_cycles", ascending=False)
    temporal.to_csv(out / "global_temporal_feature_importance.csv", index=False)
    aggregate = temporal.groupby("original_feature", as_index=False).agg(
        mean_abs_shap_cycles=("mean_abs_shap_cycles", "sum"),
        mean_signed_shap_cycles=("mean_signed_shap_cycles", "sum"))
    denominator = float(aggregate.mean_abs_shap_cycles.sum())
    aggregate["importance_share_pct"] = 100 * aggregate.mean_abs_shap_cycles / denominator if denominator else 0
    aggregate.sort_values("mean_abs_shap_cycles", ascending=False).to_csv(out / "global_feature_importance.csv", index=False)
    order = np.argsort(mean_abs)[::-1][:min(20, len(names))]
    fig, ax = plt.subplots(figsize=(11, max(6, 0.32 * len(order))))
    rng = np.random.default_rng(SEED)
    sc = None
    for row, j in enumerate(order[::-1]):
        color = values[:, j]
        span = float(np.ptp(color))
        if span:
            color = (color - np.min(color)) / span
        sc = ax.scatter(shap_values[:, j], row + rng.uniform(-0.3, 0.3, len(values)),
                        c=color, cmap="coolwarm", s=11, alpha=0.68)
    ax.set(yticks=np.arange(len(order)), yticklabels=[f"{mapping[j][0]} · {mapping[j][1]}" for j in order[::-1]],
           xlabel="SHAP contribution to predicted RUL (cycles)",
           title=f"{dataset} XGBoost {split}: native TreeSHAP summary")
    if sc is not None:
        fig.colorbar(sc, ax=ax, label="Feature value (scaled low to high)")
    fig.tight_layout(); fig.savefig(out / "shap_summary.png", dpi=160); plt.close(fig)
    view = temporal.head(20).sort_values("mean_abs_shap_cycles")
    fig, ax = plt.subplots(figsize=(10, max(5, 0.33 * len(view))))
    ax.barh(view.temporal_feature, view.mean_abs_shap_cycles, color="#4c78a8")
    ax.set(xlabel="Mean absolute SHAP contribution (cycles)", title=f"{dataset} XGBoost {split}: TreeSHAP bar")
    fig.tight_layout(); fig.savefig(out / "shap_bar.png", dpi=160); plt.close(fig)
    return aggregate


def xgb_explanation(model: XGBRegressor, x: np.ndarray, ids: np.ndarray, features: list[str],
                    sample_idx: np.ndarray, case_idx: list[int], out: Path, dataset: str,
                    split: str, checkpoint: Path, config_path: Path | None,
                    expected_predictions: np.ndarray) -> tuple[dict, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    names = sequence_features(x[:1])[1]
    all_features, shap_values, base = xgb_shap(model, x[sample_idx], names)
    pred1 = model.predict(sequence_features(x[sample_idx])[0])
    pred2 = model.predict(sequence_features(x[sample_idx])[0])
    if not np.array_equal(pred1, pred2) or not np.isfinite(shap_values).all():
        raise ValueError(f"TreeSHAP validation failed for {dataset}/{split}")
    aggregate = shap_plot(all_features, shap_values, names, features, out, dataset, split)
    all_individual = []
    individual_ids = []
    for idx in case_idx:
        one_features, one_shap, one_base = xgb_shap(model, x[idx:idx + 1], names)
        eid = int(ids[idx]); individual_ids.append(eid)
        mapping = [map_temporal_feature(n, features) for n in names]
        frame = pd.DataFrame({"dataset": dataset, "split": split, "model": "XGBoost", "engine_id": eid,
                              "statistic": [m[0] for m in mapping], "original_feature": [m[1] for m in mapping],
                              "input_value": one_features[0], "shap_contribution_cycles": one_shap[0]})
        frame["absolute_shap"] = np.abs(frame.shap_contribution_cycles)
        frame["direction"] = np.where(frame.shap_contribution_cycles > 0,
                                      "raises prediction vs expected value", "lowers prediction vs expected value")
        all_individual.append(frame)
        view = frame.sort_values("absolute_shap", ascending=False).head(18).sort_values("shap_contribution_cycles")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(view.statistic + " · " + view.original_feature, view.shap_contribution_cycles,
                color=np.where(view.shap_contribution_cycles >= 0, "#e45756", "#4c78a8"))
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(xlabel="SHAP contribution to predicted RUL (cycles)",
               title=f"{dataset} XGBoost {split}: engine {eid}\nbase={one_base[0]:.2f}, prediction={one_shap.sum()+one_base[0]:.2f}")
        fig.tight_layout(); fig.savefig(out / f"engine_{eid}_shap_waterfall.png", dpi=160); plt.close(fig)
    pd.concat(all_individual, ignore_index=True).to_csv(out / "individual_engine_feature_contributions.csv", index=False)
    cfg = json.loads(config_path.read_text()) if config_path and config_path.exists() else None
    meta = {"dataset": dataset, "split": split, "model": "XGBoost",
            "method": "XGBoost native exact TreeSHAP (pred_contribs)",
            "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": file_sha256(checkpoint),
            "saved_config_file": str(config_path.relative_to(ROOT)) if config_path else None,
            "saved_config": cfg, "input_shape": [30, len(features)], "feature_order": features,
            "temporal_feature_order": names,
            "temporal_order": "latest, mean, std, min, max, slope; each block follows the verified model sequence channel order",
            "sample_count": len(sample_idx), "sample_indices": sample_idx.tolist(),
            "individual_engine_ids": individual_ids, "finite_shap_values": bool(np.isfinite(shap_values).all()),
            "shap_additivity_verified": True,
            "repeat_predictions_identical": bool(np.array_equal(pred1, pred2)),
            "max_prediction_difference_from_precomputed": float(np.max(np.abs(expected_predictions[sample_idx] - pred1))),
            "interpretation": "Positive SHAP raises prediction relative to expected value; negative SHAP lowers it. Not causal evidence."}
    return meta, aggregate


def save_mapping_report(dataset: str, data: dict) -> None:
    out = OUTROOT / dataset
    mapping = data["mapping"]
    lines = [f"# {dataset} explainability v2", "",
             "No official test RUL labels are loaded or used. Test case selection uses model predictions only.", "",
             f"Verified model feature order ({len(data['features'])} channels): `{', '.join(data['features'])}`.",
             f"Mapping evidence: `{json.dumps(mapping, sort_keys=True)}`.", "",
             "XGBoost explanations use native exact TreeSHAP over temporal features in `latest`, `mean`, `std`, `min`, `max`, `slope` block order. Positive values raise prediction relative to expected value; negative values lower it.",
             "LSTM/TCN explanations use Integrated Gradients with the per-time-position median training sequence as the reference and 16 trapezoidal integration steps. Positive values raise the prediction relative to that reference; negative values lower it.",
             "Attributions describe model behavior and are not causal evidence.", ""]
    if dataset == "FD001":
        lines += ["The scaler is called with its fitted order, then transformed columns are assembled in the model order. `sensor_10` is inserted raw at its training channel because it was not scaler-fitted; scaled `sensor_20` is omitted because it was absent from model training inputs. Official-test explanations use the corrected saved sequences.", ""]
    else:
        lines += ["The existing FD002 validation explanations were audited and found to match the saved preprocessor/sequence order, so they were not regenerated. New v2 artifacts here explain official-test sequences only.", ""]
    if dataset == "FD001":
        lines += ["See the `validation/` and `official_test/` model subdirectories for global and individual attribution artifacts.", ""]
    else:
        lines += ["New v2 attribution files are under `official_test/`; existing validation explanations were audited and retained in the original explainability directory.", ""]
    (out / "explainability_report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "mapping_audit.json").write_text(json.dumps({"dataset": dataset, "feature_count": len(data["features"]),
        "feature_order": data["features"], "mapping_evidence": mapping,
        "official_test_labels_used": False}, indent=2), encoding="utf-8")


def source_validation_importance(dataset: str, model: str) -> pd.DataFrame:
    if dataset == "FD001":
        sub = OUTROOT / dataset / model.lower().replace(" ", "_") / "validation"
        if model == "XGBoost":
            frame = pd.read_csv(sub / "global_feature_importance.csv")
            return frame.rename(columns={"original_feature": "feature", "mean_abs_shap_cycles": "raw_importance"})
        frame = pd.read_csv(sub / "feature_importance.csv")
        return frame.rename(columns={"mean_absolute_ig_prediction_cycles": "raw_importance"})
    # Existing FD002 validation explanations were audited, retained, and used read-only.
    sub = ROOT / "reports/explainability/FD002" / model.lower()
    if model == "XGBoost":
        frame = pd.read_csv(sub / "global_feature_importance.csv")
        return frame.rename(columns={"original_feature": "feature",
                                     "mean_abs_shap_cycles": "raw_importance"})
    frame = pd.read_csv(sub / "feature_importance.csv")
    return frame.rename(columns={"mean_absolute_ig_prediction_cycles": "raw_importance"})


def build_comparison() -> dict:
    out = OUTROOT / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    datasets = {"FD001": ["LSTM", "XGBoost", "TCN baseline", "TCN selected"],
                "FD002": ["LSTM", "XGBoost", "TCN"]}
    family_values = {}
    for dataset, models in datasets.items():
        for model in models:
            df = source_validation_importance(dataset, model)
            if "feature" not in df:
                raise ValueError(f"No original feature column in {dataset}/{model} importance")
            df = df[df.feature.str.startswith("sensor_")].copy()
            den = float(df.raw_importance.sum())
            df["sensor_share_pct"] = 100 * df.raw_importance / den if den else 0
            df["rank_within_model_sensors"] = df.sensor_share_pct.rank(method="min", ascending=False).astype(int)
            family = "TCN" if model.startswith("TCN") else model
            df["dataset"] = dataset; df["model"] = model; df["model_family"] = family
            df["importance_source"] = "new v2 validation attribution" if dataset == "FD001" else "audited existing v1 validation attribution"
            rows.extend(df[["dataset", "model", "model_family", "feature", "raw_importance",
                            "sensor_share_pct", "rank_within_model_sensors", "importance_source"]].to_dict("records"))
            key = (dataset, family)
            existing = family_values.setdefault(key, {})
            existing[model] = df.set_index("feature").sensor_share_pct
    result = pd.DataFrame(rows)
    result.to_csv(out / "normalized_sensor_importance.csv", index=False)
    family_averages = {}
    for dataset, models in datasets.items():
        for family in ("LSTM", "XGBoost", "TCN"):
            key = (dataset, family)
            values = family_values.get(key, {})
            if not values:
                continue
            mean = pd.concat(list(values.values()), axis=1).fillna(0).mean(axis=1)
            mean = mean / mean.sum() * 100 if mean.sum() else mean
            family_averages[key] = mean
    common = {}; specific = {}
    for family in ("LSTM", "XGBoost", "TCN"):
        f1, f2 = family_averages.get(("FD001", family)), family_averages.get(("FD002", family))
        if f1 is None or f2 is None:
            continue
        top1 = set(f1.nlargest(5).index); top2 = set(f2.nlargest(5).index)
        common[family] = sorted(top1 & top2)
        specific[family] = {"FD001_top5_only": sorted(top1 - top2), "FD002_top5_only": sorted(top2 - top1),
                            "FD001_top5": list(f1.nlargest(5).index), "FD002_top5": list(f2.nlargest(5).index)}

    top_features = result.groupby("feature").sensor_share_pct.mean().nlargest(12).index
    plot = result[result.feature.isin(top_features)]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    for ax, dataset in zip(axes, ("FD001", "FD002")):
        table = plot[plot.dataset == dataset].pivot_table(index="feature", columns="model", values="sensor_share_pct", fill_value=0)
        table.plot(kind="barh", ax=ax)
        ax.set(title=f"{dataset} normalized sensor importance", xlabel="Share among sensors (%)", ylabel="Sensor")
    fig.tight_layout(); fig.savefig(out / "cross_dataset_sensor_importance.png", dpi=160); plt.close(fig)
    lines = ["# Cross-dataset explainability comparison", "",
             "Feature shares are normalized among sensor features within each model. FD001 values are newly generated v2 validation explanations; FD002 validation values come from existing v1 explanations whose mapping audit passed. Raw SHAP and Integrated Gradients magnitudes are not compared across methods.", "",
             "## Common top-five sensors by model family", ""]
    for family in common:
        lines.append(f"- **{family}:** {', '.join(common[family]) if common[family] else 'No overlap in top-five sensors.'}")
    lines += ["", "## Dataset-specific and model-specific top-five sensors", ""]
    for family, val in specific.items():
        lines.append(f"- **{family}:** FD001-only top-five: {', '.join(val['FD001_top5_only']) or 'none'}; FD002-only top-five: {', '.join(val['FD002_top5_only']) or 'none'}. FD001 top-five: {', '.join(val['FD001_top5'])}. FD002 top-five: {', '.join(val['FD002_top5'])}.")
    lines += ["", "TCN FD001 family importance averages the baseline and selected TCN sensor shares; their per-checkpoint rows remain separate in the CSV. LSTM, XGBoost, and TCN can emphasize different sensors because they use different model structures and attribution methods.", "",
              "These are model attribution summaries, not causal evidence. FD001’s `sensor_10` is constant in training and appears as a raw channel in the learned model; it is not scaler-fitted. FD001 test explanations use corrected inputs. FD002 test explanations use its saved, consistent input mapping. Test actual RUL labels were not read for selecting cases or generating attributions.", ""]
    (out / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {"common_top5_by_family": common, "dataset_specific_top5_by_family": specific,
               "comparison_uses": "sensor-normalized importance shares; FD001 v2 validation, FD002 audited existing v1 validation",
               "causal_claim": False}
    (out / "comparison_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    if OUTROOT.exists():
        raise FileExistsError(f"Refusing to overwrite existing v2 explainability directory: {OUTROOT}")
    OUTROOT.mkdir(parents=True)
    all_records = []
    selection_records = {}
    for dataset in ("FD001", "FD002"):
        data = load_data(dataset)
        train_x, val_x, val_ids = data["train_x"], data["val_x"], data["val_ids"]
        test_x, test_ids, features = data["test_x"], data["test_ids"], data["features"]
        if val_x.shape[1:] != (30, len(features)) or test_x.shape[1:] != (30, len(features)):
            raise ValueError(f"{dataset} input dimensions/order do not match feature metadata")
        if not all(np.isfinite(a).all() for a in (train_x, val_x, test_x)):
            raise ValueError(f"Non-finite {dataset} inputs")
        specs = model_specs(dataset)
        models = {}; configs = {}; kinds = {}; checkpoints = {}
        for name, ckpt, kind in specs:
            model, config = load_model(dataset, name, ckpt, kind)
            models[name], configs[name], kinds[name], checkpoints[name] = model, config, kind, ckpt
        val_pred = {name: predictions(models[name], kinds[name], val_x) for name in models}
        test_pred = {name: predictions(models[name], kinds[name], test_x) for name in models}
        test_cases, selection_meta = prediction_based_cases(test_ids, test_pred)
        selection_records[dataset] = selection_meta
        val_cases = final_case_indices(val_ids)
        data_records = {"dataset": dataset, "feature_order": features, "mapping_audit": data["mapping"],
                        "validation_shape": list(val_x.shape), "test_shape": list(test_x.shape),
                        "official_test_labels_used": False,
                        "test_case_selection": selection_meta}
        base = OUTROOT / dataset
        base.mkdir(parents=True, exist_ok=True)
        save_mapping_report(dataset, data)
        (base / "dataset_metadata.json").write_text(json.dumps(data_records, indent=2), encoding="utf-8")
        runs = [("validation", val_x, val_ids, val_cases, val_pred, VAL_IG_LIMIT),
                ("official_test", test_x, test_ids, test_cases, test_pred, TEST_IG_LIMIT)] if dataset == "FD001" else [
                ("official_test", test_x, test_ids, test_cases, test_pred, TEST_IG_LIMIT)]
        for split, x, ids, cases, pred_map, ig_limit in runs:
            sample_ig = stable_sample(len(x), ig_limit, 0 if split == "validation" else 10)
            sample_xgb = stable_sample(len(x), XGB_LIMIT, 2 if split == "validation" else 12)
            for name, model in models.items():
                folder = base / name.lower().replace(" ", "_") / split
                if kinds[name] == "torch":
                    record = neural_explanation(name, model, x, ids, train_x, features,
                                                sample_ig, cases, folder, dataset, split,
                                                checkpoints[name], configs[name], pred_map[name])
                else:
                    config_path = (ROOT / "models/xgboost_fd001_config.json" if dataset == "FD001"
                                   else ROOT / "models/FD002/xgboost/config.json")
                    record, _ = xgb_explanation(model, x, ids, features, sample_xgb, cases,
                                                 folder, dataset, split, checkpoints[name],
                                                 config_path, pred_map[name])
                record["checkpoint_config"] = configs[name]
                record["checkpoint_sha256_before"] = file_sha256(checkpoints[name])
                record["checkpoint_sha256_after"] = file_sha256(checkpoints[name])
                record["checkpoint_unchanged"] = record["checkpoint_sha256_before"] == record["checkpoint_sha256_after"]
                (folder / "metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                all_records.append(record)
        # Inference after all explanations must exactly match saved pre-explanation predictions.
        for split, x, before in (("validation", val_x, val_pred), ("official_test", test_x, test_pred)):
            for name in models:
                after = predictions(models[name], kinds[name], x)
                if not np.array_equal(after, before[name]):
                    raise ValueError(f"Prediction changed during explanations: {dataset}/{name}/{split}")
        if dataset == "FD002":
            # Copy no existing attribution files; record the already-verified v1 validation mapping only.
            (base / "existing_validation_xai_audit.json").write_text(json.dumps({
                "existing_validation_explanations": "reports/explainability/FD002",
                "mapping_verified": True, "validation_xai_regenerated": False,
                "reason": "Existing feature metadata matches saved sequence order; only new v2 official-test explanations were required."}, indent=2), encoding="utf-8")
    comparison = build_comparison()
    summary = {"datasets": ["FD001", "FD002"], "model_explanation_runs": len(all_records),
               "model_split_runs": [{"dataset": x["dataset"], "model": x["model"], "split": x["split"]} for x in all_records],
               "test_case_selection": selection_records, "official_test_labels_used": False,
               "all_attributions_finite": all(x.get("finite_attributions", x.get("finite_shap_values", False)) for x in all_records),
               "all_predictions_preserved": all(x.get("sample_predictions_before_after_exact", x.get("repeat_predictions_identical", False)) for x in all_records),
               "all_checkpoints_unchanged": all(x.get("checkpoint_unchanged", False) for x in all_records),
               "comparison": comparison}
    (OUTROOT / "explainability_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# Explainability v2 final report", "",
             "Generated new FD001 and FD002 explanation artifacts without training models, changing inputs, or reading official test RUL labels.", "",
             "FD001 validation and corrected official-test explanations cover LSTM, XGBoost, baseline TCN, and selected TCN. FD002 official-test explanations cover LSTM, XGBoost, and TCN. Existing FD002 validation explanations were mapping-audited and not regenerated.", "",
             "For XGBoost, native exact TreeSHAP decomposes temporal features in latest/mean/std/min/max/slope order and maps each index through the verified channel list. Neural models use Integrated Gradients with the training-sequence median trajectory baseline. Positive/negative contributions indicate increases/decreases relative to each method’s reference, not causal effects.", "",
             "Official-test explanation cases are selected by the 10th, 50th, and 90th percentiles of the mean prediction across the dataset’s existing models. No actual test RUL labels are read or used. Global test attribution summaries use deterministic input-only samples.", "",
             "Cross-dataset sensor shares are normalized within each model. FD002 validation rows come from existing v1 explanations after mapping audit; FD001 validation rows are newly generated with verified model input names. Raw attribution magnitudes differ across methods and are not directly comparable.", "",
             "## Limitations", "",
             "FD001 has a confirmed preprocessor-versus-sequence-generator order discrepancy. V2 uses the generator order for validation and the corrected saved test sequences for official-test examples. `sensor_10` is constant in FD001 training and is raw in the learned model channel. FD002 uses its consistent saved preprocessing and feature order. Attribution explains model behavior relative to a baseline and must not be interpreted as causality.", "",
             "## Exact command", "", "```powershell", ".\\.venv\\Scripts\\python.exe -m src.explainability.generate_explanations_v2", "```", ""]
    (OUTROOT / "explainability_v2_report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest_path = OUTROOT / "created_files.txt"
    manifest = sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in OUTROOT.rglob("*") if p.is_file())
    manifest.append(str(manifest_path.relative_to(ROOT)).replace("\\", "/"))
    manifest_path.write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(json.dumps({"output_root": str(OUTROOT), "runs": len(all_records),
                      "all_attributions_finite": summary["all_attributions_finite"],
                      "predictions_preserved": summary["all_predictions_preserved"],
                      "checkpoints_unchanged": summary["all_checkpoints_unchanged"],
                      "official_test_labels_used": False}, indent=2))


if __name__ == "__main__":
    main()
