"""Explicit FD001 TCN training command; importing this module does not train."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from src.models.tcn_model import TCNRegressor

def main():
 p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=50);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--learning-rate',type=float,default=1e-3);p.add_argument('--seed',type=int,default=42);p.add_argument('--hidden-channels',type=int,default=32);p.add_argument('--num-levels',type=int,default=4);p.add_argument('--kernel-size',type=int,default=3);p.add_argument('--dropout',type=float,default=.2);p.add_argument('--patience',type=int,default=8);a=p.parse_args()
 if min(a.epochs,a.batch_size,a.hidden_channels,a.num_levels,a.kernel_size,a.patience)<1 or a.learning_rate<=0:p.error('dimensions, epochs, batch size, patience and learning rate must be positive')
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 root=Path(__file__).resolve().parents[2];data=root/'data/processed'
 def load(name):
  with np.load(data/name,allow_pickle=False) as z:return z['X'],z['y']
 xt,yt=load('train_FD001_sequences.npz');xv,yv=load('validation_FD001_sequences.npz')
 tr=DataLoader(TensorDataset(torch.from_numpy(xt),torch.from_numpy(yt)),batch_size=a.batch_size,shuffle=True);va=DataLoader(TensorDataset(torch.from_numpy(xv),torch.from_numpy(yv)),batch_size=a.batch_size)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=TCNRegressor(xt.shape[-1],a.hidden_channels,a.num_levels,a.kernel_size,a.dropout).to(device);opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3);loss_fn=nn.MSELoss()
 models=root/'models';models.mkdir(exist_ok=True);logs=root/'logs';logs.mkdir(exist_ok=True);hist={'train_loss':[],'validation_loss':[]};best=float('inf');stale=0
 for epoch in range(a.epochs):
  model.train();tl=[]
  for xx,yy in tr:
   xx,yy=xx.to(device),yy.to(device);opt.zero_grad();loss=loss_fn(model(xx),yy);loss.backward();opt.step();tl.append(loss.item())
  model.eval();vl=[]
  with torch.no_grad():
   for xx,yy in va:vl.append(loss_fn(model(xx.to(device)),yy.to(device)).item())
  train_loss=float(np.mean(tl));val_loss=float(np.mean(vl));hist['train_loss'].append(train_loss);hist['validation_loss'].append(val_loss);sched.step(val_loss);print(f'epoch {epoch+1}/{a.epochs} train_mse={train_loss:.4f} validation_mse={val_loss:.4f}')
  if val_loss<best:
   best=val_loss;stale=0;torch.save({'model_state_dict':model.state_dict(),'config':vars(a)},models/'tcn_fd001_best.pt')
  else:
   stale+=1
   if stale>=a.patience:print('Early stopping');break
 (logs/'tcn_fd001_history.json').write_text(json.dumps({'config':vars(a),'history':hist},indent=2))
if __name__=='__main__':main()
