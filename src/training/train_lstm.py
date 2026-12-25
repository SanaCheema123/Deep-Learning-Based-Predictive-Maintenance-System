"""Train the FD001 LSTM explicitly via CLI; importing this module never trains."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.models.lstm_model import LSTMRegressor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50); p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-size", type=int, default=64); p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=.2); p.add_argument("--patience", type=int, default=8)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1: p.error("epochs, batch-size, patience must be positive")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    root = Path(__file__).resolve().parents[2]; data = root / "data/processed"
    def load(name):
        with np.load(data / name, allow_pickle=False) as f: return f["X"], f["y"]
    xt, yt = load("train_FD001_sequences.npz"); xv, yv = load("validation_FD001_sequences.npz")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = DataLoader(TensorDataset(torch.from_numpy(xt), torch.from_numpy(yt)), batch_size=args.batch_size, shuffle=True)
    valid = DataLoader(TensorDataset(torch.from_numpy(xv), torch.from_numpy(yv)), batch_size=args.batch_size)
    model = LSTMRegressor(xt.shape[-1], args.hidden_size, args.num_layers, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr); scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
    loss_fn = nn.MSELoss(); history = {"train_loss": [], "validation_loss": []}; best, stale = float("inf"), 0
    out = root / "models"; out.mkdir(exist_ok=True)
    for epoch in range(args.epochs):
        model.train(); losses=[]
        for x,y in train:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); optimizer.step(); losses.append(loss.item())
        model.eval(); vloss=[]; preds=[]
        with torch.no_grad():
            for x,y in valid:
                x,y=x.to(device),y.to(device); pred=model(x); vloss.append(loss_fn(pred,y).item()); preds.extend(pred.cpu().numpy())
        tl,vl=float(np.mean(losses)),float(np.mean(vloss)); history["train_loss"].append(tl); history["validation_loss"].append(vl); scheduler.step(vl)
        print(f"epoch {epoch+1}/{args.epochs} train_mse={tl:.4f} validation_mse={vl:.4f}")
        if vl < best:
            best,stale=vl,0
            torch.save({"model_state_dict":model.state_dict(),"config":vars(args)},out/"lstm_fd001_best.pt")
        else: stale+=1
        if stale>=args.patience: print("Early stopping"); break
    with open(root/"logs/lstm_fd001_history.json","w") as f: json.dump({"history":history,"config":vars(args)},f,indent=2)
    print(json.dumps({"validation_mae":mean_absolute_error(yv,preds),"validation_rmse":mean_squared_error(yv,preds)**.5,"validation_r2":r2_score(yv,preds)}))

if __name__ == "__main__": main()
