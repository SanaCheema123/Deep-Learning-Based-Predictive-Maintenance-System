"""Generate validation-input explanations for saved FD001 and FD002 models."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from xgboost import XGBRegressor

from src.data.generate_sequences import FEATURES as FD001_SEQUENCE_FEATURES
from src.models.lstm_model import LSTMRegressor
from src.models.tcn_model import TCNRegressor
from src.models.xgboost_model import sequence_features

SAMPLE_SEED = 42
IG_SAMPLES = 64
IG_STEPS = 16
IG_CHUNK = 8
XGB_SAMPLES = 512
CASE_COUNT = 3
STAT_LABELS = {"latest": "latest", "mean": "mean", "std": "standard_deviation",
               "min": "minimum", "max": "maximum", "slope": "slope"}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def deterministic_sample(n: int, count: int, seed: int) -> np.ndarray:
    if n <= count:
        return np.arange(n, dtype=np.int64)
    return np.sort(np.random.default_rng(seed).choice(n, size=count, replace=False)).astype(np.int64)


def final_case_indices(engine_ids: np.ndarray) -> list[int]:
    unique = np.sort(np.unique(engine_ids))
    if len(unique) == 0:
        raise ValueError("No validation engine IDs available for individual explanations")
    positions = sorted(set((0, len(unique) // 2, len(unique) - 1)))
    result = []
    for pos in positions[:CASE_COUNT]:
        matches = np.flatnonzero(engine_ids == unique[pos])
        result.append(int(matches[-1]))
    return result


def ig_attributions(model: torch.nn.Module, inputs: np.ndarray, baseline: np.ndarray,
                    steps: int = IG_STEPS, chunk_size: int = IG_CHUNK) -> np.ndarray:
    """Trapezoidal Integrated Gradients for sequence regression on CPU."""
    model.eval()
    result = []
    alphas = torch.linspace(0.0, 1.0, steps, dtype=torch.float32)
    for start in range(0, len(inputs), chunk_size):
        batch = torch.from_numpy(np.asarray(inputs[start:start + chunk_size], dtype=np.float32))
        base = torch.from_numpy(np.asarray(baseline, dtype=np.float32)).expand_as(batch)
        delta = batch - base
        path = base.unsqueeze(0) + alphas[:, None, None, None] * delta.unsqueeze(0)
        path = path.reshape(-1, batch.shape[1], batch.shape[2]).requires_grad_(True)
        prediction = model(path)
        grad = torch.autograd.grad(prediction.sum(), path, create_graph=False)[0]
        grad = grad.reshape(steps, len(batch), batch.shape[1], batch.shape[2])
        grad[0] *= 0.5; grad[-1] *= 0.5
        avg_grad = grad.sum(dim=0) / (steps - 1)
        result.append((delta * avg_grad).detach().cpu().numpy())
    return np.concatenate(result, axis=0)


def predict_torch(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval(); preds = []
    with torch.no_grad():
        for start in range(0, len(x), 128):
            preds.append(model(torch.from_numpy(np.asarray(x[start:start + 128], dtype=np.float32))).numpy())
    return np.concatenate(preds).reshape(-1)


def map_temporal_feature(name: str, raw_features: list[str]) -> tuple[str, str]:
    statistic, index = name.rsplit("_", 1)
    return STAT_LABELS.get(statistic, statistic), raw_features[int(index)]


def xgb_shap(model: XGBRegressor, x: np.ndarray, names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features, generated_names = sequence_features(x)
    if generated_names != names:
        raise ValueError("XGBoost temporal feature order is inconsistent")
    best = int(model.best_iteration)
    dm = xgb.DMatrix(features, feature_names=names)
    contrib = model.get_booster().predict(dm, pred_contribs=True, iteration_range=(0, best + 1))
    pred = model.predict(features, iteration_range=(0, best + 1))
    shap_values, base = contrib[:, :-1], contrib[:, -1]
    additive_pred = shap_values.sum(axis=1) + base
    if not np.allclose(additive_pred, pred, rtol=1e-4, atol=1e-4):
        raise RuntimeError("TreeSHAP contributions do not sum to model predictions")
    return features, shap_values, base


def individual_case_table(dataset: str, model_name: str, case_engine_ids: list[int],
                          indices: list[int], engine_ids: np.ndarray, attrs: np.ndarray,
                          predictions: np.ndarray, base_predictions: np.ndarray,
                          feature_names: list[str], out: Path) -> None:
    rows = []
    for case_number, idx in enumerate(indices):
        eid = int(case_engine_ids[case_number])
        signed = attrs[case_number]
        for t in range(signed.shape[0]):
            for f, fname in enumerate(feature_names):
                rows.append({"dataset": dataset, "model": model_name, "engine_id": eid,
                             "window_time_index_oldest_0": t, "input_feature": fname,
                             "ig_attribution_prediction_cycles": float(signed[t, f]),
                             "model_prediction_rul": float(predictions[case_number]),
                             "training_median_baseline_prediction_rul": float(base_predictions[case_number])})
        fig, ax = plt.subplots(figsize=(11, max(5, 0.35 * len(feature_names))))
        hm = ax.imshow(signed.T, aspect="auto", cmap="coolwarm", interpolation="nearest")
        ax.set(yticks=np.arange(len(feature_names)), yticklabels=feature_names,
               xlabel="Window time index (0 oldest, 29 newest)", ylabel="Input feature",
               title=f"{dataset} {model_name}: engine {eid} Integrated Gradients")
        fig.colorbar(hm, ax=ax, label="Attribution (predicted RUL cycles)")
        fig.tight_layout(); fig.savefig(out / f"engine_{eid}_ig_heatmap.png", dpi=160); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "individual_engine_attributions.csv", index=False)


def explain_neural(dataset: str, model_name: str, model: torch.nn.Module, checkpoint_path: Path,
                   xval: np.ndarray, engine_ids: np.ndarray, feature_names: list[str],
                   train_x: np.ndarray, out: Path, selection_indices: np.ndarray,
                   case_indices: list[int]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    # Training-derived median trajectory is a neutral reference in the model's preprocessed space.
    baseline = np.median(train_x, axis=0).astype(np.float32)
    sample_x = xval[selection_indices].astype(np.float32)
    pred_before = predict_torch(model, sample_x)
    attrs = ig_attributions(model, sample_x, baseline)
    pred_after = predict_torch(model, sample_x)
    if not np.isfinite(attrs).all():
        raise RuntimeError(f"Non-finite Integrated Gradients for {dataset}/{model_name}")
    max_prediction_delta = float(np.max(np.abs(pred_before - pred_after)))
    feature_abs = np.mean(np.abs(attrs), axis=(0, 1))
    feature_signed = np.mean(attrs, axis=(0, 1))
    importance = pd.DataFrame({"feature": feature_names,
                               "mean_absolute_ig_prediction_cycles": feature_abs,
                               "mean_signed_ig_prediction_cycles": feature_signed})
    importance["importance_share_pct"] = 100 * importance.mean_absolute_ig_prediction_cycles / importance.mean_absolute_ig_prediction_cycles.sum()
    importance.sort_values("mean_absolute_ig_prediction_cycles", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    feature_time = np.mean(np.abs(attrs), axis=0)
    feature_time_signed = np.mean(attrs, axis=0)
    heat_rows = [{"time_index_oldest_0": t, "feature": feature_names[f],
                  "mean_absolute_ig_prediction_cycles": float(feature_time[t, f]),
                  "mean_signed_ig_prediction_cycles": float(feature_time_signed[t, f])}
                 for t in range(feature_time.shape[0]) for f in range(feature_time.shape[1])]
    pd.DataFrame(heat_rows).to_csv(out / "global_feature_by_time_attribution.csv", index=False)
    time_importance = np.mean(np.abs(attrs), axis=(0, 2))
    pd.DataFrame({"time_index_oldest_0": np.arange(attrs.shape[1]),
                  "mean_absolute_ig_prediction_cycles": time_importance}).to_csv(out / "time_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, max(5, 0.34 * len(feature_names))))
    img = ax.imshow(feature_time_signed.T, aspect="auto", cmap="coolwarm", interpolation="nearest")
    ax.set(yticks=np.arange(len(feature_names)), yticklabels=feature_names,
           xlabel="Window time index (0 oldest, 29 newest)", ylabel="Input feature",
           title=f"{dataset} {model_name}: mean signed Integrated Gradients")
    fig.colorbar(img, ax=ax, label="Attribution (predicted RUL cycles)")
    fig.tight_layout(); fig.savefig(out / "global_feature_time_heatmap.png", dpi=160); plt.close(fig)

    local_x = xval[case_indices].astype(np.float32)
    local_pred = predict_torch(model, local_x)
    local_attrs = ig_attributions(model, local_x, baseline)
    selected_engine_ids = [int(engine_ids[i]) for i in case_indices]
    individual_case_table(dataset, model_name, selected_engine_ids, case_indices,
                          engine_ids[case_indices], local_attrs, local_pred,
                          np.asarray([predict_torch(model, baseline[None, ...])[0]] * len(local_pred)),
                          feature_names, out)
    metadata = {"dataset": dataset, "model": model_name, "method": "Integrated Gradients",
                "baseline": "Per-time-position median of training input sequences in saved preprocessed input space; no labels used",
                "baseline_shape": list(baseline.shape), "steps": IG_STEPS,
                "integration": "trapezoidal rule", "global_sample_count": len(selection_indices),
                "global_validation_indices": selection_indices.tolist(),
                "individual_validation_engine_ids": selected_engine_ids,
                "individual_validation_indices": case_indices,
                "input_shape": [30, len(feature_names)], "feature_order": feature_names,
                "checkpoint": str(checkpoint_path.relative_to(ROOT)),
                "checkpoint_sha256": file_sha256(checkpoint_path),
                "finite_attributions": bool(np.isfinite(attrs).all() and np.isfinite(local_attrs).all()),
                "prediction_max_abs_before_after_difference": max_prediction_delta,
                "attribution_interpretation": "Positive IG increases prediction relative to the training-median baseline; negative IG decreases it. This is not causal evidence."}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"dataset": dataset, "model": model_name, "feature_names": feature_names,
            "importance": importance, "metadata": metadata}


def make_shap_summary(values: np.ndarray, shap_values: np.ndarray, names: list[str], out: Path,
                      raw_features: list[str], dataset: str) -> pd.DataFrame:
    mapped = [map_temporal_feature(n, raw_features) for n in names]
    order = np.argsort(np.mean(np.abs(shap_values), axis=0))[::-1]
    top = order[:min(20, len(order))]
    fig, ax = plt.subplots(figsize=(11, max(6, 0.32 * len(top))))
    rng = np.random.default_rng(SAMPLE_SEED)
    for row, j in enumerate(top[::-1]):
        jitter = rng.uniform(-0.32, 0.32, size=len(shap_values))
        color_values = values[:, j]
        if np.ptp(color_values) > 0:
            color_values = (color_values - color_values.min()) / np.ptp(color_values)
        sc = ax.scatter(shap_values[:, j], row + jitter, c=color_values, cmap="coolwarm", s=10, alpha=0.65)
    labels = [f"{mapped[j][0]} · {mapped[j][1]}" for j in top[::-1]]
    ax.set(yticks=np.arange(len(top)), yticklabels=labels, xlabel="SHAP contribution to predicted RUL (cycles)",
           title=f"{dataset} XGBoost: TreeSHAP summary (validation windows)")
    fig.colorbar(sc, ax=ax, label="Feature value (scaled low → high)")
    fig.tight_layout(); fig.savefig(out / "shap_summary.png", dpi=160); plt.close(fig)

    means = np.mean(np.abs(shap_values), axis=0)
    global_rows = []
    for j, name in enumerate(names):
        stat, feature = mapped[j]
        global_rows.append({"temporal_feature": f"{stat}__{feature}", "statistic": stat,
                            "original_feature": feature, "mean_abs_shap_cycles": float(means[j]),
                            "mean_signed_shap_cycles": float(np.mean(shap_values[:, j]))})
    global_df = pd.DataFrame(global_rows).sort_values("mean_abs_shap_cycles", ascending=False)
    global_df.to_csv(out / "global_temporal_feature_importance.csv", index=False)
    raw_df = global_df.groupby("original_feature", as_index=False).agg(
        mean_abs_shap_cycles=("mean_abs_shap_cycles", "sum"),
        mean_signed_shap_cycles=("mean_signed_shap_cycles", "sum"))
    raw_df["importance_share_pct"] = 100 * raw_df.mean_abs_shap_cycles / raw_df.mean_abs_shap_cycles.sum()
    raw_df.sort_values("mean_abs_shap_cycles", ascending=False).to_csv(out / "global_feature_importance.csv", index=False)

    top_df = global_df.head(20).sort_values("mean_abs_shap_cycles")
    fig, ax = plt.subplots(figsize=(10, max(5, 0.32 * len(top_df))))
    ax.barh(top_df.temporal_feature, top_df.mean_abs_shap_cycles, color="#4c78a8")
    ax.set(xlabel="Mean absolute SHAP contribution (cycles)", title=f"{dataset} XGBoost: TreeSHAP global importance")
    fig.tight_layout(); fig.savefig(out / "shap_bar.png", dpi=160); plt.close(fig)
    return raw_df


def explain_xgb(dataset: str, model: XGBRegressor, checkpoint_path: Path, xval: np.ndarray,
                engine_ids: np.ndarray, raw_features: list[str], out: Path,
                selection_indices: np.ndarray, case_indices: list[int]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    names = sequence_features(xval[:1])[1]
    take = selection_indices[:min(XGB_SAMPLES, len(selection_indices))]
    values, shap_values, base = xgb_shap(model, xval[take], names)
    pred_before = model.predict(sequence_features(xval[take])[0], iteration_range=(0, int(model.best_iteration) + 1))
    # Recompute after TreeSHAP; explanation must not alter booster state or predictions.
    pred_after = model.predict(sequence_features(xval[take])[0], iteration_range=(0, int(model.best_iteration) + 1))
    raw_df = make_shap_summary(values, shap_values, names, out, raw_features, dataset)
    contrib_rows = []
    individual_case_ids = []
    for idx in case_indices:
        xone = xval[idx:idx + 1]
        fone, sone, bone = xgb_shap(model, xone, names)
        eid = int(engine_ids[idx]); individual_case_ids.append(eid)
        mapped = [map_temporal_feature(n, raw_features) for n in names]
        case = pd.DataFrame({"dataset": dataset, "model": "XGBoost", "engine_id": eid,
                             "temporal_statistic": [m[0] for m in mapped],
                             "original_feature": [m[1] for m in mapped],
                             "input_value": fone[0], "shap_contribution_cycles": sone[0]})
        case["absolute_shap_contribution"] = np.abs(case.shap_contribution_cycles)
        case["direction"] = np.where(case.shap_contribution_cycles >= 0,
                                     "raises prediction vs expected value", "lowers prediction vs expected value")
        contrib_rows.append(case)
        sorted_case = case.sort_values("absolute_shap_contribution", ascending=False)
        fig, ax = plt.subplots(figsize=(10, 6))
        view = sorted_case.head(18).sort_values("shap_contribution_cycles")
        ax.barh(view.temporal_statistic + " · " + view.original_feature,
                view.shap_contribution_cycles,
                color=np.where(view.shap_contribution_cycles >= 0, "#e45756", "#4c78a8"))
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(xlabel="SHAP contribution (predicted RUL cycles)",
               title=f"{dataset} XGBoost engine {eid}: TreeSHAP contributions\nbase={bone[0]:.2f}, prediction={sone[0].sum()+bone[0]:.2f}")
        fig.tight_layout(); fig.savefig(out / f"engine_{eid}_shap_waterfall.png", dpi=160); plt.close(fig)
    pd.concat(contrib_rows, ignore_index=True).to_csv(out / "individual_engine_feature_contributions.csv", index=False)
    metadata = {"dataset": dataset, "model": "XGBoost", "method": "XGBoost native exact TreeSHAP (pred_contribs)",
                "shap_package_available": False, "global_sample_count": len(take),
                "global_validation_indices": take.tolist(), "individual_validation_engine_ids": individual_case_ids,
                "input_shape": [30, len(raw_features)], "raw_feature_order": raw_features,
                "temporal_feature_order": names,
                "temporal_feature_mapping": "sequence_features block order: latest, mean, std, min, max, slope; each block follows raw feature order",
                "checkpoint": str(checkpoint_path.relative_to(ROOT)), "checkpoint_sha256": file_sha256(checkpoint_path),
                "finite_shap_values": bool(np.isfinite(shap_values).all()),
                "prediction_max_abs_before_after_difference": float(np.max(np.abs(pred_before - pred_after))),
                "additive_shap_reconstruction_verified": True,
                "interpretation": "Positive SHAP raises the prediction relative to the model expected value; negative SHAP lowers it. Neither is causal evidence."}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"dataset": dataset, "model": "XGBoost", "feature_names": raw_features,
            "importance": raw_df, "metadata": metadata}


def load_dataset(dataset: str):
    data = ROOT / "data/processed"
    if dataset == "FD001":
        with np.load(data / "train_FD001_sequences.npz", allow_pickle=False) as z:
            train_x = z["X"].astype(np.float32)
        with np.load(data / "validation_FD001_sequences.npz", allow_pickle=False) as z:
            val_x, ids = z["X"].astype(np.float32), z["engine_id"].astype(np.int64)
        prep = __import__("joblib").load(data / "fd001_preprocessor.joblib")
        names = list(FD001_SEQUENCE_FEATURES)
        mismatch = {"preprocessor_feature_order": prep["feature_columns"],
                    "sequence_generator_feature_order": names,
                    "orders_match": prep["feature_columns"] == names,
                    "difference": "Sequence generator includes raw sensor_10 and omits preprocessor feature sensor_20; explanations follow actual sequence generator order."}
        return train_x, val_x, ids, names, mismatch
    f2 = data / "FD002/sequences"
    train_x = np.load(f2 / "X_train.npy", allow_pickle=False).astype(np.float32)
    val_x = np.load(f2 / "X_validation.npy", allow_pickle=False).astype(np.float32)
    ids = np.load(f2 / "validation_engine_ids.npy", allow_pickle=False).astype(np.int64)
    pre = __import__("joblib").load(data / "FD002/fd002_preprocessor.joblib")
    names = list(pre["feature_order"])
    return train_x, val_x, ids, names, {"preprocessor_feature_order": names,
                                       "sequence_feature_order": names, "orders_match": True,
                                       "preprocessing": "FD002 saved global setting scaler plus per-inferred-regime sensor scalers; explanations use already transformed sequences."}


def make_model(dataset: str, kind: str):
    if dataset == "FD001":
        if kind == "LSTM":
            path = ROOT / "models/lstm_fd001_best.pt"
            ck = torch.load(path, map_location="cpu", weights_only=False); c = ck["config"]
            model = LSTMRegressor(18, c["hidden_size"], c["num_layers"], c["dropout"])
        elif kind == "TCN baseline":
            path = ROOT / "models/tcn_fd001_best.pt"
            ck = torch.load(path, map_location="cpu", weights_only=False); c = ck["config"]
            model = TCNRegressor(18, c["hidden_channels"], c["num_levels"], c["kernel_size"], c["dropout"])
        elif kind == "TCN selected":
            path = ROOT / "experiments/tcn/tcn_h32_d0.1_lr0.001_b64_cap125_s42/best.pt"
            ck = torch.load(path, map_location="cpu", weights_only=False); c = ck["config"]
            model = TCNRegressor(18, c["hidden_channels"], c["num_levels"], c["kernel_size"], c["dropout"])
        else:
            path = ROOT / "models/xgboost_fd001.json"
            model = XGBRegressor(); model.load_model(path)
            return model, path, None
    else:
        if kind == "LSTM":
            path = ROOT / "models/FD002/lstm/best.pt"
            ck = torch.load(path, map_location="cpu", weights_only=False); c = ck["config"]
            model = LSTMRegressor(24, c["hidden_size"], c["num_layers"], c["dropout"])
        elif kind == "TCN":
            path = ROOT / "models/FD002/tcn/best.pt"
            ck = torch.load(path, map_location="cpu", weights_only=False); c = ck["config"]
            model = TCNRegressor(24, c["hidden_channels"], c["num_levels"], c["kernel_size"], c["dropout"])
        else:
            path = ROOT / "models/FD002/xgboost/best.json"
            model = XGBRegressor(); model.load_model(path)
            return model, path, None
    model.load_state_dict(ck["model_state_dict"]); model.eval()
    return model, path, c


def main() -> None:
    summary = []
    dataset_results = {}
    for dataset in ("FD001", "FD002"):
        train_x, val_x, engine_ids, raw_features, mapping_audit = load_dataset(dataset)
        if val_x.ndim != 3 or val_x.shape[1:] != (30, len(raw_features)):
            raise ValueError(f"Feature/sequence shape mismatch for {dataset}: {val_x.shape}, {len(raw_features)} names")
        if not np.isfinite(train_x).all() or not np.isfinite(val_x).all():
            raise ValueError(f"Non-finite inputs in {dataset}")
        base_dir = ROOT / "reports/explainability" / dataset
        base_dir.mkdir(parents=True, exist_ok=True)
        global_indices = deterministic_sample(len(val_x), IG_SAMPLES, SAMPLE_SEED)
        shap_indices = deterministic_sample(len(val_x), XGB_SAMPLES, SAMPLE_SEED + 1)
        cases = final_case_indices(engine_ids)
        types = ["LSTM", "XGBoost", "TCN baseline", "TCN selected"] if dataset == "FD001" else ["LSTM", "XGBoost", "TCN"]
        outputs = []
        xgb_path = None
        for kind in types:
            model, checkpoint_path, config = make_model(dataset, kind)
            if kind == "XGBoost":
                result = explain_xgb(dataset, model, checkpoint_path, val_x, engine_ids,
                                     raw_features, base_dir / "xgboost", shap_indices, cases)
            else:
                result = explain_neural(dataset, kind, model, checkpoint_path, val_x,
                                        engine_ids, raw_features, train_x,
                                        base_dir / kind.lower().replace(" ", "_"),
                                        global_indices, cases)
            result["checkpoint_config"] = config
            if config is not None:
                result["metadata"]["checkpoint_config"] = config
            else:
                config_path = (ROOT / "models/xgboost_fd001_config.json" if dataset == "FD001"
                               else ROOT / "models/FD002/xgboost/config.json")
                result["metadata"]["saved_configuration_file"] = str(config_path.relative_to(ROOT))
                result["metadata"]["saved_configuration_sha256"] = file_sha256(config_path)
                result["metadata"]["saved_configuration"] = json.loads(config_path.read_text())
            result["metadata"]["checkpoint_loaded_for_attribution"] = True
            (base_dir / kind.lower().replace(" ", "_") / "metadata.json").write_text(
                json.dumps(result["metadata"], indent=2), encoding="utf-8")
            outputs.append(result)
            imp = result["importance"].copy()
            if kind == "XGBoost":
                imp = imp.rename(columns={"original_feature": "feature"})
            imp["dataset"] = dataset; imp["model"] = kind
            if kind.startswith("TCN"):
                imp["model_family"] = "TCN"
            else:
                imp["model_family"] = kind
            if "importance_share_pct" not in imp:
                imp["importance_share_pct"] = 100 * imp.iloc[:, 1] / imp.iloc[:, 1].sum()
            summary.append(imp[["dataset", "model", "model_family", "feature", "importance_share_pct"]])
        dataset_results[dataset] = outputs
        dataset_meta = {"dataset": dataset, "validation_windows": int(len(val_x)),
                        "validation_engines": int(len(np.unique(engine_ids))),
                        "input_shape": list(val_x.shape), "raw_feature_order": raw_features,
                        "input_mapping_audit": mapping_audit,
                        "official_test_labels_loaded": False,
                        "global_ig_sample_count": len(global_indices), "xgboost_shap_sample_count": len(shap_indices),
                        "individual_case_engine_ids": [int(engine_ids[i]) for i in cases],
                        "attribution_method_limit": "Attributions describe model behavior relative to selected references; not causal evidence."}
        (base_dir / "dataset_metadata.json").write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")
        # Dataset report summarizes the input mapping and explainer methods.
        lines = [f"# {dataset} explainability report", "",
                 "Explanations use validation sequences only. No official test labels or official-test predictions were loaded.", "",
                 f"- Validation input shape: `{list(val_x.shape)}`; feature count: {len(raw_features)}.",
                 f"- Input features in array order: {', '.join(raw_features)}.",
                 "- Individual cases: final validation window for the first, median, and last sorted validation engine IDs.",
                 "- Neural explainers: Integrated Gradients with the per-time-position median training sequence as baseline, 16 trapezoid steps.",
                 "- XGBoost explainer: native exact TreeSHAP via XGBoost `pred_contribs`; positive contributions raise prediction relative to expected value, negative contributions lower it.",
                 "- Neural IG positive values raise the prediction relative to the training-median baseline; negative values lower it.",
                 "- All values explain model outputs and are not causal evidence.", ""]
        if dataset == "FD001":
            lines += ["## Feature-order audit", "",
                      "The FD001 preprocessor metadata and actual sequence generator disagree: the generated model input uses `sensor_10` and omits `sensor_20`, while the preprocessor feature list does the reverse. The saved validation arrays and training sequence generator define what the checkpoints actually received, so all attribution labels here follow that generator order. This discrepancy is preserved and reported; no preprocessing artifact was changed.", ""]
        limits = ("FD001 `sensor_10` is present in the sequence order even though it was identified as constant by preprocessing; it may therefore have little or no useful variation."
                  if dataset == "FD001" else
                  "FD002 input values are transformed with the saved training-fitted setting scaler and per-inferred-regime sensor scalers; attributions are in this transformed input space. The six regime assignments are inferred from operating settings, not ground-truth labels.")
        lines += ["## Model files", "", "Each model subdirectory contains global importance CSVs, temporal or feature-by-time attribution tables, individual engine attribution CSVs, plots, and metadata.", "",
                  "## Limits", "", limits + " Global importance values from SHAP and Integrated Gradients use different methods and should be compared by within-model normalized shares/ranks, not raw magnitudes.", ""]
        (base_dir / "explainability_report.md").write_text("\n".join(lines), encoding="utf-8")

    comp_dir = ROOT / "reports/explainability/comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.concat(summary, ignore_index=True)
    comparison.to_csv(comp_dir / "sensor_importance_comparison.csv", index=False)
    # Normalized share comparison allows ranking despite different attribution units.
    plot_data = comparison.groupby(["dataset", "model", "feature"], as_index=False).importance_share_pct.sum()
    top_features = plot_data.groupby("feature").importance_share_pct.sum().nlargest(15).index
    plot_data = plot_data[plot_data.feature.isin(top_features)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    for ax, dataset in zip(axes, ("FD001", "FD002")):
        subset = plot_data[plot_data.dataset == dataset]
        pivot = subset.pivot_table(index="feature", columns="model", values="importance_share_pct", fill_value=0)
        pivot.plot(kind="barh", ax=ax)
        ax.set(title=f"{dataset}: normalized global importance", xlabel="Share of model attribution (%)", ylabel="Original feature")
    fig.tight_layout(); fig.savefig(comp_dir / "dataset_model_importance_comparison.png", dpi=160); plt.close(fig)
    comp_lines = ["# Cross-dataset and cross-model explainability comparison", "",
                  "The comparison uses validation inputs only. XGBoost rows aggregate temporal TreeSHAP statistics back to each original feature; LSTM/TCN rows aggregate absolute Integrated Gradients across time. Shares normalize within each model to 100%, since the methods and units differ.", "",
                  "FD001 includes both the baseline TCN and validation-selected TCN. FD002 includes its trained TCN. Case explanations are available in each dataset/model folder; individual contributions can differ from global rankings.", "",
                  "Do not interpret feature attribution as causal effect. FD001 also has a verified feature-order discrepancy between preprocessor metadata and the sequence generator; reports use the actual sequence generator input mapping. See the FD001 report.", ""]
    (comp_dir / "comparison_report.md").write_text("\n".join(comp_lines), encoding="utf-8")
    summary_meta = {"datasets": ["FD001", "FD002"], "methods": {"XGBoost": "native exact TreeSHAP",
                    "LSTM_TCN": "Integrated Gradients (training median trajectory baseline, 16 trapezoid steps)"},
                    "global_explanation_samples": IG_SAMPLES, "xgboost_shap_samples": XGB_SAMPLES,
                    "individual_cases_per_model": CASE_COUNT,
                    "official_test_labels_used": False,
                    "fd001_tcn_models": ["baseline", "validation-selected"],
                    "fd001_feature_order_discrepancy": "actual sequence generator uses sensor_10 and omits sensor_20, unlike preprocessor metadata",
                    "comparison_scale": "within-model normalized attribution share; raw method magnitudes are not comparable"}
    (comp_dir / "comparison_metadata.json").write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")
    print(json.dumps({"output_root": str(ROOT / "reports/explainability"),
                      "datasets": {d: [r["model"] for r in rs] for d, rs in dataset_results.items()},
                      "comparison_rows": len(comparison), "official_test_labels_used": False}, indent=2))


if __name__ == "__main__":
    main()
