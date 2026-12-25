"""Train FD002 LSTM, XGBoost, and TCN using validation-only model selection."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.lstm_model import LSTMRegressor
from src.models.tcn_model import TCNRegressor
from src.models.xgboost_model import make_regressor, sequence_features
from src.training.evaluate_fd001_test import nasa_phm_score


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "split": "validation",
        "samples": int(len(actual)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
        "nasa_phm_score": float(nasa_phm_score(actual, predicted)),
    }


def load_fd002(root: Path):
    seq = root / "data/processed/FD002/sequences"
    xt = np.load(seq / "X_train.npy", allow_pickle=False)
    yt = np.load(seq / "y_train.npy", allow_pickle=False)
    xv = np.load(seq / "X_validation.npy", allow_pickle=False)
    yv = np.load(seq / "y_validation.npy", allow_pickle=False)
    train_ids = np.load(seq / "train_engine_ids.npy", allow_pickle=False)
    val_ids = np.load(seq / "validation_engine_ids.npy", allow_pickle=False)
    feature_meta = json.loads((root / "data/processed/FD002/fd002_feature_order.json").read_text())
    if xt.ndim != 3 or xv.ndim != 3 or xt.shape[1:] != (30, 24) or xv.shape[1:] != (30, 24):
        raise ValueError(f"Expected FD002 windows (N,30,24), got {xt.shape} and {xv.shape}")
    if xt.shape[0] != yt.shape[0] or xv.shape[0] != yv.shape[0] or len(feature_meta["feature_order"]) != 24:
        raise ValueError("FD002 arrays or feature-order metadata do not align")
    if set(np.unique(train_ids)) & set(np.unique(val_ids)):
        raise ValueError("Engine leakage between FD002 train and validation")
    for arr in (xt, yt, xv, yv):
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite values found in FD002 training/validation arrays")
    return xt, yt, xv, yv, train_ids, val_ids


def write_predictions(out: Path, ids: np.ndarray, actual: np.ndarray, pred: np.ndarray) -> None:
    pd.DataFrame({
        "sequence_index": np.arange(len(actual), dtype=np.int64),
        "engine_id": ids,
        "actual_rul": actual,
        "predicted_rul": pred,
        "absolute_error": np.abs(pred - actual),
    }).to_csv(out / "validation_predictions.csv", index=False)


def train_torch_model(kind: str, xt, yt, xv, yv, val_ids, root: Path, args) -> dict:
    seed_everything(args.seed)
    model_dir = root / "models/FD002" / kind.lower()
    model_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = args.lstm_batch_size if kind == "LSTM" else args.tcn_batch_size
    train_loader = DataLoader(TensorDataset(torch.from_numpy(xt), torch.from_numpy(yt)),
                              batch_size=batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(xv), torch.from_numpy(yv)),
                            batch_size=batch, shuffle=False)
    if kind == "LSTM":
        config = {"dataset": "FD002", "input_features": 24, "sequence_length": 30,
                  "hidden_size": 64, "num_layers": 1, "dropout": 0.2,
                  "learning_rate": 0.001, "batch_size": 128, "max_epochs": 50,
                  "patience": 8, "seed": args.seed, "selection_metric": "validation_mse"}
        model = LSTMRegressor(24, 64, 1, 0.2)
        epochs, patience = 50, 8
        learning_rate = 0.001
    else:
        config = {"dataset": "FD002", "input_features": 24, "sequence_length": 30,
                  "hidden_channels": 32, "num_levels": 4, "kernel_size": 3,
                  "dropout": 0.1, "learning_rate": 0.001, "batch_size": 64,
                  "max_epochs": 50, "patience": 8, "seed": args.seed,
                  "selection_metric": "validation_mse"}
        model = TCNRegressor(24, 32, 4, 3, 0.1)
        epochs, patience = 50, 8
        learning_rate = 0.001
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
    loss_fn = nn.MSELoss()
    history = {"train_mse": [], "validation_mse": []}
    best, best_epoch, stale = float("inf"), 0, 0
    checkpoint_path = model_dir / "best.pt"
    for epoch in range(epochs):
        model.train(); train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward(); optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval(); val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(float(loss_fn(model(xb), yb).cpu()))
        train_mse = float(np.mean(train_losses)); val_mse = float(np.mean(val_losses))
        history["train_mse"].append(train_mse); history["validation_mse"].append(val_mse)
        scheduler.step(val_mse)
        print(f"{kind} epoch {epoch + 1}/{epochs}: train_mse={train_mse:.6f} validation_mse={val_mse:.6f}", flush=True)
        if val_mse < best:
            best, best_epoch, stale = val_mse, epoch + 1, 0
            torch.save({"model_state_dict": model.state_dict(), "config": config,
                        "best_epoch": best_epoch, "best_validation_mse": best}, checkpoint_path)
        else:
            stale += 1
            if stale >= patience:
                print(f"{kind} early stopping at epoch {epoch + 1}", flush=True)
                break
    config["best_epoch"] = best_epoch
    config["epochs_completed"] = len(history["train_mse"])
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (model_dir / "history.json").write_text(json.dumps({"config": config, "history": history}, indent=2), encoding="utf-8")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if kind == "LSTM":
        restored = LSTMRegressor(24, 64, 1, 0.2)
    else:
        restored = TCNRegressor(24, 32, 4, 3, 0.1)
    restored.load_state_dict(saved["model_state_dict"]); restored.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(xv), batch):
            preds.append(restored(torch.from_numpy(xv[start:start + batch])).cpu().numpy())
    pred = np.concatenate(preds).reshape(-1)
    if len(pred) != len(yv) or not np.isfinite(pred).all():
        raise RuntimeError(f"Invalid {kind} validation predictions")
    write_predictions(model_dir, val_ids, yv, pred)
    metrics = get_metrics(yv, pred)
    metrics["best_epoch"] = best_epoch
    metrics["checkpoint"] = str(checkpoint_path.relative_to(root))
    (model_dir / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"model": kind, **metrics}


def train_xgboost(xt, yt, xv, yv, val_ids, root: Path, args) -> dict:
    out = root / "models/FD002/xgboost"
    out.mkdir(parents=True, exist_ok=True)
    train_features, names = sequence_features(xt)
    val_features, val_names = sequence_features(xv)
    if train_features.shape[1] != 144 or names != val_names:
        raise ValueError("FD002 XGBoost feature extraction must produce 6 * 24 features")
    config = {"dataset": "FD002", "sequence_length": 30, "input_features": 24,
              "temporal_statistics": ["latest", "mean", "std", "min", "max", "slope"],
              "extracted_feature_count": len(names), "n_estimators": 500, "max_depth": 5,
              "learning_rate": 0.04, "early_stopping_rounds": 30, "seed": args.seed,
              "selection_metric": "validation_rmse", "subsample": 0.8,
              "colsample_bytree": 0.8, "objective": "reg:squarederror",
              "eval_metric": "rmse", "n_jobs": 4, "tree_method": "hist"}
    model = make_regressor(n_estimators=500, max_depth=5, learning_rate=0.04,
                           random_state=args.seed, early_stopping_rounds=30)
    model.fit(train_features, yt, eval_set=[(val_features, yv)], verbose=False)
    best_iteration = int(model.best_iteration)
    checkpoint_path = out / "best.json"
    model.save_model(checkpoint_path)
    history = model.evals_result()
    config["best_iteration"] = best_iteration
    config["epochs_completed"] = best_iteration + 1
    config["extracted_feature_names"] = names
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps({"config": config, "evaluation_history": history}, indent=2), encoding="utf-8")
    from xgboost import XGBRegressor
    restored = XGBRegressor()
    restored.load_model(checkpoint_path)
    pred = restored.predict(val_features)
    if len(pred) != len(yv) or not np.isfinite(pred).all():
        raise RuntimeError("Invalid XGBoost validation predictions")
    write_predictions(out, val_ids, yv, pred)
    metrics = get_metrics(yv, pred)
    metrics["best_iteration"] = best_iteration
    metrics["checkpoint"] = str(checkpoint_path.relative_to(root))
    (out / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"model": "XGBoost", **metrics}


def write_comparison(root: Path, results: list[dict]) -> None:
    report_dir = root / "reports/FD002"
    report_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(results)[["model", "mae", "rmse", "r2", "nasa_phm_score", "best_epoch", "best_iteration", "checkpoint"]]
    frame.to_csv(report_dir / "model_comparison_validation.csv", index=False)
    lines = ["# FD002 validation model comparison", "",
             "Models were trained only on FD002 train sequences. Validation data was used for early stopping/model selection. Official FD002 test RUL labels were not loaded.", "",
             "| Model | MAE | RMSE | R² | NASA PHM | Best epoch / iteration | Checkpoint |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for r in results:
        selected = r.get("best_epoch", r.get("best_iteration"))
        lines.append(f"| {r['model']} | {r['mae']:.6f} | {r['rmse']:.6f} | {r['r2']:.6f} | {r['nasa_phm_score']:.6f} | {selected} | `{r['checkpoint']}` |")
    lines += ["", "Selection was based on validation MSE for LSTM and TCN, and validation RMSE/early stopping for XGBoost. No official test evaluation was performed.", ""]
    (report_dir / "model_comparison_validation.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", choices=["all", "lstm", "xgboost", "tcn"], default="all")
    parser.add_argument("--lstm-batch-size", type=int, default=128)
    parser.add_argument("--tcn-batch-size", type=int, default=64)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    xt, yt, xv, yv, train_ids, val_ids = load_fd002(root)
    results = []
    selected = ("lstm", "xgboost", "tcn") if args.models == "all" else (args.models,)
    if "lstm" in selected:
        results.append(train_torch_model("LSTM", xt, yt, xv, yv, val_ids, root, args))
    if "xgboost" in selected:
        results.append(train_xgboost(xt, yt, xv, yv, val_ids, root, args))
    if "tcn" in selected:
        results.append(train_torch_model("TCN", xt, yt, xv, yv, val_ids, root, args))
    write_comparison(root, results)
    print(json.dumps({"train_unique_engines": int(len(np.unique(train_ids))),
                      "validation_unique_engines": int(len(np.unique(val_ids))),
                      "results": results}, indent=2))


if __name__ == "__main__":
    main()
