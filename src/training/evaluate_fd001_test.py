"""Evaluate the saved FD001 LSTM on NASA's official test split."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.models.lstm_model import LSTMRegressor

RAW_COLUMNS = ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]

def nasa_phm_score(actual, predicted):
    """Asymmetric NASA score: underestimation incurs steeper exponential cost."""
    d = np.asarray(predicted) - np.asarray(actual)
    return float(np.where(d < 0, np.expm1(-d / 13), np.expm1(d / 10)).sum())

def build_test_windows(raw_path, rul_path, preprocessor, window=30):
    df = pd.read_csv(raw_path, sep=r"\s+", header=None)
    if df.shape[1] != 26: raise ValueError(f"Expected 26 raw columns, found {df.shape[1]}")
    df.columns = RAW_COLUMNS
    labels = np.loadtxt(rul_path, dtype=np.float64).reshape(-1)
    engines = sorted(df.engine_id.unique())
    if len(engines) != len(labels): raise ValueError(f"Engine/label count mismatch: {len(engines)} vs {len(labels)}")
    features = preprocessor["feature_columns"]
    scaler = preprocessor["scaler"]
    if len(features) != 18 or scaler.n_features_in_ != len(features): raise ValueError("Preprocessor feature dimensions do not match FD001 LSTM")
    xs=[]
    for eid in engines:
        e=df[df.engine_id==eid].sort_values("cycle")
        values=scaler.transform(e[features].to_numpy(dtype=np.float64)).astype(np.float32)
        if not np.isfinite(values).all(): raise ValueError(f"Non-finite scaled values for engine {eid}")
        xs.append(values[-window:])
    if any(len(x)!=window for x in xs): raise ValueError("Test engine shorter than requested window")
    return np.stack(xs), labels.astype(np.float32), np.asarray(engines)

def main():
    root=Path(__file__).resolve().parents[2]; raw=root/"data/raw"
    pre=joblib.load(root/"data/processed/fd001_preprocessor.joblib")
    x,y,ids=build_test_windows(raw/"test_FD001.txt",raw/"RUL_FD001.txt",pre)
    ckpt=torch.load(root/"models/lstm_fd001_best.pt",map_location="cpu",weights_only=False)
    c=ckpt["config"]; model=LSTMRegressor(x.shape[-1],c["hidden_size"],c["num_layers"],c["dropout"]); model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    with torch.no_grad(): pred=model(torch.from_numpy(x)).numpy()
    err=np.abs(pred-y); out=root/"reports"; out.mkdir(exist_ok=True)
    pd.DataFrame({"engine_id":ids,"actual_rul":y,"predicted_rul":pred,"absolute_error":err}).to_csv(out/"fd001_official_test_predictions.csv",index=False)
    metrics={"split":"official_test","engines":len(ids),"mae":float(mean_absolute_error(y,pred)),"rmse":float(mean_squared_error(y,pred)**.5),"r2":float(r2_score(y,pred)),"nasa_phm_score":nasa_phm_score(y,pred),"phm_score_definition":"sum(exp(-d/13)-1 if d<0 else exp(d/10)-1), d=prediction-actual"}
    import json
    (out/"fd001_official_test_metrics.json").write_text(json.dumps(metrics,indent=2))
    fig,ax=plt.subplots(); ax.scatter(y,pred); ax.plot([0,max(y.max(),pred.max())],[0,max(y.max(),pred.max())],"r--"); ax.set(xlabel="Official actual RUL",ylabel="Predicted RUL",title="FD001 official test: actual vs predicted"); fig.savefig(out/"fd001_official_test_actual_vs_predicted.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(); ax.axhline(0,color="black",lw=1); ax.scatter(ids,pred-y); ax.set(xlabel="Engine ID",ylabel="Prediction − actual (cycles)",title="FD001 official test residuals"); fig.savefig(out/"fd001_official_test_residuals.png",dpi=150); plt.close(fig)
    print(json.dumps(metrics,indent=2))

if __name__=="__main__": main()
