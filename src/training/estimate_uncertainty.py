"""Validation-calibrated uncertainty for existing FD001/FD002 checkpoints.

Run calibration and test evaluation as separate commands. Calibration never
loads official test labels; test labels are opened only after the frozen
validation calibrators and all test predictions have been written/created.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, roc_auc_score
from xgboost import XGBRegressor

from src.models.lstm_model import LSTMRegressor
from src.models.tcn_model import TCNRegressor
from src.models.xgboost_model import sequence_features

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/uncertainty"
COVERAGES = (0.50, 0.80, 0.90)
PASSES = 50
SEED = 42042
BATCH = 128
KNN = 30
EPS = 1e-6

SPECS = {
    "FD001": {
        "LSTM": ("torch", "models/lstm_fd001_best.pt"),
        "TCN baseline": ("torch", "models/tcn_fd001_best.pt"),
        "TCN selected": ("torch", "experiments/tcn/tcn_h32_d0.1_lr0.001_b64_cap125_s42/best.pt"),
        "XGBoost": ("xgb", "models/xgboost_fd001.json"),
    },
    "FD002": {
        "LSTM": ("torch", "models/FD002/lstm/best.pt"),
        "TCN": ("torch", "models/FD002/tcn/best.pt"),
        "XGBoost": ("xgb", "models/FD002/xgboost/best.json"),
    },
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def load_validation(dataset: str):
    if dataset == "FD001":
        with np.load(ROOT / "data/processed/validation_FD001_sequences.npz", allow_pickle=False) as z:
            return z["X"].astype(np.float32), z["y"].astype(np.float64), z["engine_id"].astype(np.int64)
    p = ROOT / "data/processed/FD002/sequences"
    return (np.load(p / "X_validation.npy", allow_pickle=False).astype(np.float32),
            np.load(p / "y_validation.npy", allow_pickle=False).astype(np.float64),
            np.load(p / "validation_engine_ids.npy", allow_pickle=False).astype(np.int64))


def load_test_inputs(dataset: str):
    if dataset == "FD001":
        p = ROOT / "reports/FD001/corrected_official_test"
        return (np.load(p / "corrected_test_sequences.npy", allow_pickle=False).astype(np.float32),
                np.load(p / "corrected_test_engine_ids.npy", allow_pickle=False).astype(np.int64),
                json.loads((p / "corrected_preprocessing_metadata.json").read_text(encoding="utf-8")))
    p = ROOT / "data/processed/FD002/sequences"
    return (np.load(p / "X_test.npy", allow_pickle=False).astype(np.float32),
            np.load(p / "test_engine_ids.npy", allow_pickle=False).astype(np.int64),
            json.loads((p / "fd002_sequence_metadata.json").read_text(encoding="utf-8")))


def verify_input_block(dataset: str, x: np.ndarray, ids: np.ndarray, metadata: dict,
                       split: str) -> None:
    feature_count = 18 if dataset == "FD001" else 24
    if x.ndim != 3 or x.shape[1:] != (30, feature_count):
        raise ValueError(f"{dataset} {split} shape mismatch: {x.shape}")
    if len(ids) != len(x) or len(np.unique(ids)) != len(ids) or not np.isfinite(x).all():
        raise ValueError(f"{dataset} {split} IDs or input values are invalid")
    if dataset == "FD001" and split == "official_test":
        from src.data.generate_sequences import FEATURES
        if metadata.get("model_input_feature_order") != list(FEATURES) or metadata.get("scaler_was_refit") is not False:
            raise ValueError("FD001 corrected test mapping/scaler audit failed")
        if metadata.get("shape") != list(x.shape) or metadata.get("test_engine_ids") != ids.tolist():
            raise ValueError("FD001 corrected test metadata does not match saved arrays")
    if dataset == "FD002" and split == "official_test":
        if metadata.get("feature_count") != feature_count or metadata.get("feature_order") is None:
            raise ValueError("FD002 saved feature metadata is incomplete")
        saved_order = json.loads((ROOT / "data/processed/FD002/fd002_feature_order.json").read_text(encoding="utf-8"))["feature_order"]
        if metadata.get("feature_order") != saved_order:
            raise ValueError("FD002 saved sequence and preprocessor feature orders disagree")
        if metadata.get("official_test_rul_values_loaded") is not False:
            raise ValueError("FD002 sequence metadata indicates test labels were loaded during preprocessing")


def load_model(dataset: str, name: str):
    kind, relative = SPECS[dataset][name]
    path = ROOT / relative
    if kind == "xgb":
        model = XGBRegressor()
        model.load_model(path)
        return model, kind, path, None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["config"]
    features = 18 if dataset == "FD001" else 24
    if name == "LSTM":
        model = LSTMRegressor(features, c["hidden_size"], c["num_layers"], c["dropout"])
        if c["num_layers"] == 1 and model.lstm.dropout != 0:
            raise ValueError("Unexpected internal LSTM dropout for one-layer checkpoint")
    else:
        model = TCNRegressor(features, c["hidden_channels"], c["num_levels"], c["kernel_size"], c["dropout"])
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    dropout_modules = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    for m in dropout_modules:
        m.train()
    if not dropout_modules:
        raise ValueError(f"{dataset}/{name} has no active dropout modules")
    return model, kind, path, {"config": c, "active_dropout_layers": len(dropout_modules),
                              "dropout_probability": float(c["dropout"]),
                              "batch_norm_layers": sum(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())}


def torch_once(model, x: np.ndarray) -> np.ndarray:
    pieces = []
    with torch.no_grad():
        for start in range(0, len(x), BATCH):
            pieces.append(model(torch.from_numpy(x[start:start + BATCH])).cpu().numpy().reshape(-1))
    return np.concatenate(pieces).astype(np.float64)


def mc_predict(model, x: np.ndarray, seed: int = SEED, passes: int = PASSES) -> np.ndarray:
    result = []
    for i in range(passes):
        torch.manual_seed(seed + i)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + i)
        result.append(torch_once(model, x))
    return np.stack(result, axis=0)


def point_predictions(model, kind: str, x: np.ndarray) -> np.ndarray:
    if kind == "torch":
        # Deterministic point prediction uses all dropout layers in eval mode.
        model.eval()
        pred = torch_once(model, x)
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()
        return pred
    return np.asarray(model.predict(sequence_features(x)[0]), dtype=np.float64)


def xgb_local_scale(pred: np.ndarray, actual: np.ndarray, reference_pred: np.ndarray,
                    reference_actual: np.ndarray, leave_one_out: bool = False) -> np.ndarray:
    residual = np.asarray(reference_pred, dtype=np.float64) - np.asarray(reference_actual, dtype=np.float64)
    result = np.empty(len(pred), dtype=np.float64)
    for i, value in enumerate(pred):
        distances = np.abs(reference_pred - value)
        if leave_one_out:
            distances[i] = np.inf
        neighbors = np.argsort(distances, kind="stable")[:min(KNN, len(distances) - int(leave_one_out))]
        result[i] = max(float(np.sqrt(np.mean(np.square(residual[neighbors])))), EPS)
    return result


def conformal_quantile(scores: np.ndarray, coverage: float) -> float:
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    rank = min(len(scores), int(math.ceil((len(scores) + 1) * coverage)))
    return float(scores[max(rank - 1, 0)])


def make_intervals(center: np.ndarray, scale: np.ndarray, factors: dict) -> dict:
    output = {}
    for cov in COVERAGES:
        q = factors[f"{int(cov * 100)}"]
        radius = q * scale
        key = str(int(cov * 100))
        output[key] = (center - radius, center + radius)
    return output


def interval_metrics(y: np.ndarray, intervals: dict) -> dict:
    out = {}
    for key, (lo, hi) in intervals.items():
        cov = int(key) / 100
        alpha = 1 - cov
        width = hi - lo
        below = np.maximum(lo - y, 0)
        above = np.maximum(y - hi, 0)
        score = width + (2 / alpha) * (below + above)
        out[key] = {"nominal_coverage": cov, "empirical_coverage": float(np.mean((y >= lo) & (y <= hi))),
                    "mean_interval_width": float(np.mean(width)), "mean_interval_score": float(np.mean(score))}
    return out


def relationship_metrics(y: np.ndarray, center: np.ndarray, uncertainty: np.ndarray,
                         error_threshold: float) -> dict:
    abs_error = np.abs(center - y)
    corr = float(pd.Series(uncertainty).corr(pd.Series(abs_error), method="spearman"))
    risks = []
    order = np.argsort(uncertainty, kind="stable")
    for pct in range(10, 101, 10):
        n = max(1, int(math.ceil(len(y) * pct / 100)))
        risks.append({"retained_fraction": pct / 100, "mae": float(np.mean(abs_error[order[:n]]))})
    aurc = float(np.trapezoid([r["mae"] for r in risks], [r["retained_fraction"] for r in risks]))
    flagged = abs_error >= error_threshold
    auc = float(roc_auc_score(flagged, uncertainty)) if len(np.unique(flagged)) == 2 else None
    return {"spearman_uncertainty_absolute_error": corr if np.isfinite(corr) else None,
            "error_detection_threshold_from_validation_abs_error_p75": float(error_threshold),
            "error_detection_auroc": auc, "risk_coverage_curve": risks,
            "risk_coverage_area_trapezoid": aurc}


def validation_frame(dataset: str, name: str, model, kind: str, x: np.ndarray,
                     y: np.ndarray, ids: np.ndarray) -> tuple[pd.DataFrame, dict]:
    if kind == "torch":
        draws = mc_predict(model, x)
        repeat_x = x[:min(32, len(x))]
        repeat_a = mc_predict(model, repeat_x)
        repeat_b = mc_predict(model, repeat_x)
        if not np.array_equal(repeat_a, repeat_b):
            raise ValueError(f"MC Dropout repeatability failed: {dataset}/{name}")
        mean = draws.mean(axis=0)
        std = draws.std(axis=0, ddof=1)
        var = draws.var(axis=0, ddof=1)
        if not np.any(std > 0):
            raise ValueError(f"MC Dropout did not vary: {dataset}/{name}")
        raw = {"50": (np.percentile(draws, 25, axis=0), np.percentile(draws, 75, axis=0)),
               "80": (np.percentile(draws, 10, axis=0), np.percentile(draws, 90, axis=0)),
               "90": (np.percentile(draws, 5, axis=0), np.percentile(draws, 95, axis=0))}
        scale = np.maximum(std, EPS)
        model_info = {"mc_passes": PASSES, "seed": SEED, "repeatable_exactly": True,
                      "stochastic_variation_confirmed": True, "active_dropout_layers": sum(isinstance(m, torch.nn.Dropout) for m in model.modules()),
                      "batch_norm_layers": 0, "mean_draw_std": float(std.mean()), "max_draw_std": float(std.max())}
    else:
        mean = point_predictions(model, kind, x)
        scale = xgb_local_scale(mean, y, mean, y, leave_one_out=True)
        std = scale
        var = scale ** 2
        raw = {"50": (mean - scale * 0.67448975, mean + scale * 0.67448975),
               "80": (mean - scale * 1.28155157, mean + scale * 1.28155157),
               "90": (mean - scale * 1.64485363, mean + scale * 1.64485363)}
        model_info = {"method": "K-nearest validation residual scale (K=30), leave-one-out for calibration rows",
                      "uncertainty_scale_assumption": "Nearby deterministic XGBoost predictions have locally comparable residual scale; not a probabilistic guarantee."}
    scores = np.abs(mean - y) / scale
    factors = {str(int(cov * 100)): conformal_quantile(scores, cov) for cov in COVERAGES}
    intervals = make_intervals(mean, scale, factors)
    frame = pd.DataFrame({"engine_id": ids, "actual_rul": y, "predicted_rul_mean": mean,
                          "predictive_std_or_local_residual_scale": std,
                          "predictive_variance_or_local_scale_squared": var,
                          "absolute_error": np.abs(mean - y)})
    for key, (lo, hi) in raw.items():
        prefix = "raw_percentile" if kind == "torch" else "gaussian_reference"
        frame[f"{prefix}_lower_{key}"] = lo; frame[f"{prefix}_upper_{key}"] = hi
    for key, (lo, hi) in intervals.items():
        frame[f"calibrated_lower_{key}"] = lo; frame[f"calibrated_upper_{key}"] = hi
    info = {"calibration_factors": factors, "validation_interval_metrics": interval_metrics(y, intervals),
            "uncalibrated_reference_interval_metrics": interval_metrics(y, raw),
            "error_threshold_p75": float(np.percentile(np.abs(mean - y), 75)),
            "validation_uncertainty_relationship": relationship_metrics(y, mean, scale, float(np.percentile(np.abs(mean-y),75))),
            "model_method_details": model_info,
            "uncertainty_scale_definition": "MC predictive standard deviation" if kind == "torch" else "K-nearest validation residual RMS scale"}
    return frame, info


def plot_validation(name: str, frame: pd.DataFrame, info: dict, folder: Path) -> None:
    keys = ["50", "80", "90"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="ideal")
    ax.plot([int(k)/100 for k in keys], [info["validation_interval_metrics"][k]["empirical_coverage"] for k in keys], "o-", label="calibrated")
    ax.plot([int(k)/100 for k in keys], [info["uncalibrated_reference_interval_metrics"][k]["empirical_coverage"] for k in keys], "s-", label="uncalibrated reference")
    ax.set(xlabel="Nominal coverage", ylabel="Validation empirical coverage", title=f"{name}: validation interval calibration", xlim=(0,1), ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(folder/"validation_calibration.png",dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5)); order=np.argsort(frame.predictive_std_or_local_residual_scale.to_numpy())
    x=np.arange(len(order)); ax.plot(x, frame.predicted_rul_mean.to_numpy()[order], color="#4c78a8", linewidth=1, label="mean prediction")
    for key,color in zip(keys,("#72b7b2","#f2cf5b","#e45756")):
        ax.fill_between(x,frame[f"calibrated_lower_{key}"].to_numpy()[order],frame[f"calibrated_upper_{key}"].to_numpy()[order],color=color,alpha=.22,label=f"{key}% interval")
    ax.set(xlabel="Validation engines sorted by uncertainty",ylabel="RUL cycles",title=f"{name}: calibrated validation intervals");ax.legend();fig.tight_layout();fig.savefig(folder/"validation_intervals.png",dpi=160);plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,5));ax.scatter(frame.predictive_std_or_local_residual_scale,frame.absolute_error,s=12,alpha=.45);ax.set(xlabel="Uncertainty scale",ylabel="Absolute prediction error",title=f"{name}: validation uncertainty vs error");fig.tight_layout();fig.savefig(folder/"validation_error_uncertainty.png",dpi=160);plt.close(fig)
    curve=info["validation_uncertainty_relationship"]["risk_coverage_curve"];fig,ax=plt.subplots(figsize=(6,5));ax.plot([r["retained_fraction"] for r in curve],[r["mae"] for r in curve],"o-");ax.set(xlabel="Fraction retained (lowest uncertainty)",ylabel="MAE of retained engines",title=f"{name}: validation risk-coverage");fig.tight_layout();fig.savefig(folder/"validation_risk_coverage.png",dpi=160);plt.close(fig)


def calibration_phase() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite uncertainty output directory: {OUT}")
    OUT.mkdir(parents=True)
    manifest = {"phase": "validation calibration", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "official_test_labels_loaded": False, "coverage_levels": list(COVERAGES), "mc_passes": PASSES,
                "seed": SEED, "interval_method": "validation-calibrated normalized split-conformal quantiles",
                "neural_scale": "MC Dropout sample standard deviation", "xgboost_method": "K=30 nearest validation residual RMS, leave-one-out for calibration rows",
                "models": {}, "input_warning": "Validation RUL targets use the capped training target convention; official test RUL remains uncapped."}
    for dataset, models in SPECS.items():
        x, y, ids = load_validation(dataset)
        verify_input_block(dataset, x, ids, {}, "validation")
        if len(y) != len(x) or not np.isfinite(y).all():
            raise ValueError(f"{dataset} validation targets are invalid")
        dsdir = OUT / dataset; dsdir.mkdir()
        for name, (kind, relative) in models.items():
            model, _, checkpoint, details = load_model(dataset, name)
            pred_frame, info = validation_frame(dataset, name, model, kind, x, y, ids)
            folder = dsdir / slug(name); folder.mkdir()
            pred_frame.to_csv(folder / "validation_uncertainty.csv", index=False)
            plot_validation(name, pred_frame, info, folder)
            info.update({"dataset": dataset, "model": name, "checkpoint": relative, "checkpoint_sha256": sha(checkpoint),
                         "validation_samples": int(len(y)), "validation_engine_count": int(len(np.unique(ids))),
                         "calibration_uses_validation_only": True, "official_test_labels_loaded": False,
                         "checkpoint_details": details})
            (folder / "validation_metrics.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            manifest["models"][f"{dataset}/{name}"] = {"checkpoint": relative, "checkpoint_sha256": sha(checkpoint),
                "calibration_factors": info["calibration_factors"], "uncertainty_scale_definition": info["uncertainty_scale_definition"],
                "model_method_details": info["model_method_details"], "validation_metrics": info["validation_interval_metrics"],
                "uncalibrated_reference_metrics": info["uncalibrated_reference_interval_metrics"],
                "error_threshold_p75": info["error_threshold_p75"], "validation_uncertainty_relationship": info["validation_uncertainty_relationship"],
                "checkpoint_details": details}
    path = OUT / "frozen_calibration.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "frozen_calibration.sha256").write_text(sha(path) + "\n", encoding="ascii")
    write_dataset_reports(manifest, test=False)
    print(json.dumps({"phase":"calibration complete","calibration_sha256":sha(path),"models":len(manifest["models"]),"official_test_labels_loaded":False},indent=2))


def test_phase() -> None:
    frozen_path = OUT / "frozen_calibration.json"
    if not frozen_path.exists():
        raise FileNotFoundError("Run --phase calibrate before test evaluation")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    recorded_hash = (OUT / "frozen_calibration.sha256").read_text(encoding="ascii").strip()
    if sha(frozen_path) != recorded_hash:
        raise ValueError("Frozen calibration file hash does not match its recorded digest")
    if any((OUT / ds / "test_metrics.json").exists() for ds in SPECS):
        raise FileExistsError("Held-out uncertainty outputs already exist; refusing to overwrite")
    test_values = {}
    checkpoint_before = {}
    # Compute all input-only predictions before opening any official label file.
    for dataset, models in SPECS.items():
        x, ids, input_meta = load_test_inputs(dataset)
        verify_input_block(dataset, x, ids, input_meta, "official_test")
        test_values[dataset] = (x, ids, input_meta, {})
        for name, (kind, relative) in models.items():
            model, _, checkpoint, _ = load_model(dataset, name)
            checkpoint_before[relative] = sha(checkpoint)
            if kind == "torch":
                draws = mc_predict(model, x)
                check_x = x[:min(32,len(x))]
                check_a = mc_predict(model, check_x); check_b = mc_predict(model, check_x)
                if not np.array_equal(check_a, check_b):
                    raise ValueError(f"Test MC repeatability failed for {dataset}/{name}")
                mean, scale = draws.mean(0), np.maximum(draws.std(0,ddof=1),EPS)
                raw = {"50":(np.percentile(draws,25,axis=0),np.percentile(draws,75,axis=0)),"80":(np.percentile(draws,10,axis=0),np.percentile(draws,90,axis=0)),"90":(np.percentile(draws,5,axis=0),np.percentile(draws,95,axis=0))}
                method={"mc_passes":PASSES,"seed":SEED,"repeatable_exactly":True,"stochastic_variation_confirmed":bool(np.any(scale>0))}
            else:
                mean=point_predictions(model,kind,x)
                vx,vy,_=load_validation(dataset)
                vmodel,_,_,_=load_model(dataset,name)
                vp=point_predictions(vmodel,kind,vx)
                scale=xgb_local_scale(mean,np.zeros_like(mean),vp,vy,leave_one_out=False)
                raw={"50":(mean-scale*.67448975,mean+scale*.67448975),"80":(mean-scale*1.28155157,mean+scale*1.28155157),"90":(mean-scale*1.64485363,mean+scale*1.64485363)}
                method={"method":"K-nearest validation residual scale (K=30)","uncertainty_scale_assumption":"Nearby deterministic XGBoost predictions have locally comparable residual scale; not a probabilistic guarantee."}
            factors=frozen["models"][f"{dataset}/{name}"]["calibration_factors"]
            calibrated=make_intervals(mean,scale,factors)
            frame=pd.DataFrame({"engine_id":ids,"predicted_rul_mean":mean,"predictive_std_or_local_residual_scale":scale,"predictive_variance_or_local_scale_squared":scale**2})
            prefix = "raw_percentile" if kind == "torch" else "gaussian_reference"
            for key,(lo,hi) in raw.items(): frame[f"{prefix}_lower_{key}"]=lo;frame[f"{prefix}_upper_{key}"]=hi
            for key,(lo,hi) in calibrated.items(): frame[f"calibrated_lower_{key}"]=lo;frame[f"calibrated_upper_{key}"]=hi
            test_values[dataset][3][name]=(frame,method,checkpoint)
    if not all(np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy()).all() for _,_,_,models in test_values.values() for frame,_,_ in models.values()):
        raise ValueError("Non-finite test uncertainty outputs before label access")
    # Calibration and predictions are frozen at this point. Official labels are opened only now.
    labels={"FD001":np.loadtxt(ROOT/"data/raw/RUL_FD001.txt",dtype=np.float64).reshape(-1),
            "FD002":np.loadtxt(ROOT/"data/raw/RUL_FD002.txt",dtype=np.float64).reshape(-1)}
    outputs={}
    for dataset, (x,ids,input_meta,models) in test_values.items():
        y=labels[dataset]
        if len(y)!=len(ids) or not np.isfinite(y).all(): raise ValueError(f"Official test labels mismatch for {dataset}")
        ddir=OUT/dataset; rows=[]; metrics={}
        for name,(frame,method,checkpoint) in models.items():
            if len(frame)!=len(y): raise ValueError("Prediction/label count mismatch")
            frame=frame.copy();frame["actual_rul"]=y;frame["absolute_error"]=np.abs(frame.predicted_rul_mean-y)
            intervals={k:(frame[f"calibrated_lower_{k}"].to_numpy(),frame[f"calibrated_upper_{k}"].to_numpy()) for k in ("50","80","90")}
            prefix = "raw_percentile" if SPECS[dataset][name][0] == "torch" else "gaussian_reference"
            raw={k:(frame[f"{prefix}_lower_{k}"].to_numpy(),frame[f"{prefix}_upper_{k}"].to_numpy()) for k in ("50","80","90")}
            m={"held_out_test_interval_metrics":interval_metrics(y,intervals),"uncalibrated_reference_interval_metrics":interval_metrics(y,raw),
               "test_uncertainty_relationship":relationship_metrics(y,frame.predicted_rul_mean.to_numpy(),frame.predictive_std_or_local_residual_scale.to_numpy(),frozen["models"][f"{dataset}/{name}"]["error_threshold_p75"]),
               "point_prediction_metrics":{"mae":float(mean_absolute_error(y,frame.predicted_rul_mean))},
               "calibration_source":"validation only; held-out test labels used only for these final metrics",
               "frozen_calibration_sha256":recorded_hash,"method_details":method,"test_input_metadata":input_meta}
            metrics[name]=m; frame.to_csv(ddir/f"{slug(name)}_test_uncertainty.csv",index=False)
            for k in ("50","80","90"):
                rows.append({"dataset":dataset,"model":name,"nominal_coverage":int(k),**m["held_out_test_interval_metrics"][k]})
        # Per-dataset comparison metrics and plots.
        pd.DataFrame(rows).to_csv(ddir/"test_interval_comparison.csv",index=False)
        (ddir/"test_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
        plot_test(dataset,models,labels[dataset],ddir)
        write_dataset_reports(frozen,dataset=dataset,test=True,metrics=metrics)
        outputs[dataset]=metrics
    for rel,digest in checkpoint_before.items():
        if sha(ROOT/rel)!=digest: raise ValueError(f"Checkpoint changed during uncertainty run: {rel}")
    make_comparison_report(outputs,recorded_hash)
    print(json.dumps({"phase":"held-out evaluation complete","calibration_frozen_sha256":recorded_hash,"datasets":list(outputs),"checkpoints_unchanged":True,"official_labels_opened_after_calibration":True},indent=2))


def plot_test(dataset: str, models: dict, y: np.ndarray, folder: Path) -> None:
    fig,axes=plt.subplots(1,len(models),figsize=(6*len(models),5),squeeze=False)
    for ax,(name,(frame,_,_)) in zip(axes[0],models.items()):
        order=np.argsort(frame.engine_id.to_numpy());x=np.arange(len(order));mean=frame.predicted_rul_mean.to_numpy()[order]
        ax.plot(x,y[order],color="black",alpha=.7,label="actual RUL");ax.plot(x,mean,color="#4c78a8",label="mean prediction")
        for k,color in (("50","#72b7b2"),("80","#f2cf5b"),("90","#e45756")):
            ax.fill_between(x,frame[f"calibrated_lower_{k}"].to_numpy()[order],frame[f"calibrated_upper_{k}"].to_numpy()[order],color=color,alpha=.17,label=f"{k}% interval")
        ax.set(title=name,xlabel="Engine order",ylabel="RUL cycles");ax.legend(fontsize=8)
    fig.suptitle(f"{dataset} held-out calibrated prediction intervals");fig.tight_layout();fig.savefig(folder/"test_prediction_intervals.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,len(models),figsize=(6*len(models),5),squeeze=False)
    for ax,(name,(frame,_,_)) in zip(axes[0],models.items()):
        u=frame.predictive_std_or_local_residual_scale.to_numpy();e=np.abs(frame.predicted_rul_mean.to_numpy()-y);ax.scatter(u,e,s=18,alpha=.7);ax.set(title=name,xlabel="Uncertainty scale",ylabel="Absolute error")
    fig.suptitle(f"{dataset} held-out uncertainty versus absolute error");fig.tight_layout();fig.savefig(folder/"test_error_vs_uncertainty.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,len(models),figsize=(6*len(models),5),squeeze=False)
    for ax,(name,(frame,_,_)) in zip(axes[0],models.items()):
        order=np.argsort(frame.predictive_std_or_local_residual_scale.to_numpy(),kind="stable");err=np.abs(frame.predicted_rul_mean.to_numpy()-y);xx=[];rr=[]
        for pct in range(10,101,10):
            n=max(1,int(math.ceil(len(y)*pct/100)));xx.append(pct/100);rr.append(float(np.mean(err[order[:n]])))
        ax.plot(xx,rr,"o-");ax.set(title=name,xlabel="Fraction retained (lowest uncertainty)",ylabel="MAE")
    fig.suptitle(f"{dataset} held-out risk-coverage");fig.tight_layout();fig.savefig(folder/"test_risk_coverage.png",dpi=160);plt.close(fig)


def write_dataset_reports(frozen: dict, test: bool, dataset: str | None = None, metrics: dict | None = None) -> None:
    datasets=[dataset] if dataset else list(SPECS)
    for ds in datasets:
        path=OUT/ds/"uncertainty_report.md"; lines=[f"# {ds} uncertainty estimation", "",
            "MC Dropout uses the saved LSTM/TCN checkpoint with only explicit Dropout modules in training mode. Parameters remain fixed; BatchNorm is absent. The one-layer LSTM has no recurrent-stack dropout, so stochasticity comes from its Dropout head. Fifty stochastic forward passes use a fixed per-pass seed sequence.", "",
            "Neural intervals use validation-calibrated normalized split-conformal factors applied to MC predictive standard deviation. XGBoost uses a 30-neighbor validation residual RMS scale, then validation-calibrated normalized residual quantiles. The XGBoost local-scale assumption is not a probabilistic guarantee. Validation labels use capped training targets; official test RUL is uncapped.", "",
            "Raw MC percentile bands are diagnostic intervals. XGBoost reference bands use Gaussian quantile multipliers on its local residual scale and are not probabilistic guarantees. Calibrated intervals are the validation-frozen intervals evaluated below. Neither interval family is a conditional guarantee; exchangeability and validation-to-test similarity are assumptions.", ""]
        for name in SPECS[ds]:
            key=f"{ds}/{name}"; c=frozen["models"][key]; lines += [f"## {name}", "",f"Checkpoint: `{c['checkpoint']}` (SHA-256 `{c['checkpoint_sha256']}`).", "", "Validation-calibrated interval metrics:", "", "| Nominal | Coverage | Mean width | Mean interval score |","|---:|---:|---:|---:|"]
            for k,v in c["validation_metrics"].items(): lines.append(f"| {int(k)}% | {v['empirical_coverage']:.3f} | {v['mean_interval_width']:.3f} | {v['mean_interval_score']:.3f} |")
            if test and metrics:
                m=metrics[name];lines += ["", "Held-out official-test metrics (labels accessed after frozen calibration):", "", "| Nominal | Coverage | Mean width | Mean interval score |", "|---:|---:|---:|---:|"]
                for k,v in m["held_out_test_interval_metrics"].items():lines.append(f"| {int(k)}% | {v['empirical_coverage']:.3f} | {v['mean_interval_width']:.3f} | {v['mean_interval_score']:.3f} |")
                rel={k:v["empirical_coverage"]-c["validation_metrics"][k]["empirical_coverage"] for k,v in m["held_out_test_interval_metrics"].items()}
                lines += ["",f"Coverage degradation (test minus validation): `{json.dumps(rel,sort_keys=True)}`.",f"Test Spearman uncertainty/error correlation: {m['test_uncertainty_relationship']['spearman_uncertainty_absolute_error']}; error-detection AUROC: {m['test_uncertainty_relationship']['error_detection_auroc']}.",""]
        lines += ["## Limitations", "", "Calibration uses the single saved validation split, and test targets are not used to adjust interval factors. The test set has only 100 FD001 or 259 FD002 engines. Capped validation targets versus uncapped test labels may reduce coverage for high-RUL engines. MC Dropout is an approximate model uncertainty method, not a full posterior. The XGBoost local residual method relies on local residual comparability. Risk-coverage and error-detection results are cohort diagnostics.", ""]
        path.write_text("\n".join(lines),encoding="utf-8")


def make_comparison_report(results: dict, frozen_hash: str) -> None:
    p=OUT/"comparison";p.mkdir(exist_ok=True)
    rows=[]
    for ds,models in results.items():
        for model,m in models.items():
            for k,v in m["held_out_test_interval_metrics"].items(): rows.append({"dataset":ds,"model":model,"nominal_coverage":int(k),**v})
    pd.DataFrame(rows).to_csv(p/"held_out_interval_comparison.csv",index=False)
    lines=["# FD001/FD002 uncertainty comparison","","Calibration factors were fitted on each dataset's validation split and frozen before official-test labels were opened. Test results below are held-out evaluation only.","","| Dataset | Model | Nominal | Test coverage | Mean width | Interval score | Test−validation coverage |","|---|---|---:|---:|---:|---:|---:|"]
    frozen=json.loads((OUT/"frozen_calibration.json").read_text(encoding="utf-8"))
    for row in rows:
        nominal_key=str(int(round(row["nominal_coverage"]*100)))
        c=frozen["models"][f"{row['dataset']}/{row['model']}"]["validation_metrics"][nominal_key]
        lines.append(f"| {row['dataset']} | {row['model']} | {int(round(row['nominal_coverage']*100))}% | {row['empirical_coverage']:.3f} | {row['mean_interval_width']:.3f} | {row['mean_interval_score']:.3f} | {row['empirical_coverage']-c['empirical_coverage']:+.3f} |")
    lines += ["","## Method and interpretation","","Neural uncertainty is MC Dropout standard deviation. XGBoost uncertainty is a local validation residual RMS scale. Coverage and error-ranking statistics describe these held-out cohorts; they do not establish conditional coverage or a probabilistic guarantee. No official test label was used for calibration or method selection.","","## Exact commands","","```powershell",".\\.venv\\Scripts\\python.exe -m src.training.estimate_uncertainty --phase calibrate",".\\.venv\\Scripts\\python.exe -m src.training.estimate_uncertainty --phase test","```","",f"Frozen calibration SHA-256: `{frozen_hash}`.",""]
    (p/"uncertainty_comparison_report.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--phase",choices=("calibrate","test"),required=True);args=parser.parse_args()
    if args.phase=="calibrate":calibration_phase()
    else:test_phase()


if __name__=="__main__": main()
