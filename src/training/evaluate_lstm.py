"""Evaluate a saved checkpoint on validation sequences and write diagnostic plots."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.models.lstm_model import LSTMRegressor

def main():
    root=Path(__file__).resolve().parents[2]; data=root/"data/processed"; ckpt=torch.load(root/"models/lstm_fd001_best.pt",map_location="cpu",weights_only=False)
    with np.load(data/"validation_FD001_sequences.npz",allow_pickle=False) as f: x,y=f["X"],f["y"]
    cfg=ckpt["config"]; model=LSTMRegressor(x.shape[-1],cfg["hidden_size"],cfg["num_layers"],cfg["dropout"]); model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    with torch.no_grad(): pred=model(torch.from_numpy(x)).numpy()
    report={"split":"validation","mae":float(mean_absolute_error(y,pred)),"rmse":float(mean_squared_error(y,pred)**.5),"r2":float(r2_score(y,pred))}
    (root/"reports").mkdir(exist_ok=True); (root/"reports/lstm_validation_metrics.json").write_text(json.dumps(report,indent=2))
    fig,ax=plt.subplots(); ax.scatter(y,pred,s=8,alpha=.4); ax.plot([y.min(),y.max()],[y.min(),y.max()],"r--"); ax.set(xlabel="Actual RUL",ylabel="Predicted RUL",title="LSTM validation predictions"); fig.savefig(root/"reports/lstm_actual_vs_predicted.png",dpi=150); plt.close(fig)
    history=json.loads((root/"logs/lstm_fd001_history.json").read_text())["history"]
    fig,ax=plt.subplots(); ax.plot(history["train_loss"],label="Training"); ax.plot(history["validation_loss"],label="Validation"); ax.set(xlabel="Epoch",ylabel="MSE",title="LSTM training history"); ax.legend(); fig.savefig(root/"reports/lstm_loss_curves.png",dpi=150); plt.close(fig)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
