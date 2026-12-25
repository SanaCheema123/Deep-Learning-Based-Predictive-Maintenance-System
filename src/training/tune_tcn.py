"""Controlled validation-only TCN experiments; never reads official test data."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.models.tcn_model import TCNRegressor

# Compact staged plan: 8 architecture/optimizer trials at cap 125, then three
# target-cap trials using the strongest first-stage configuration.
BASE_PLAN = [
 (16,.1,.0005,64,125),(16,.2,.001,128,125),
 (32,.1,.001,64,125),(32,.2,.0005,128,125),
 (32,.3,.001,128,125),(64,.1,.0005,128,125),
 (64,.2,.001,64,125),(64,.3,.0005,64,125),
]

def main():
 p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=50);p.add_argument('--patience',type=int,default=8);p.add_argument('--seed',type=int,default=42);p.add_argument('--target-cap',type=int,choices=[125,150,200,0],default=None,help='0 means uncapped; omitted runs staged plan');p.add_argument('--hidden-channels',type=int);p.add_argument('--dropout',type=float);p.add_argument('--learning-rate',type=float);p.add_argument('--batch-size',type=int);a=p.parse_args()
 root=Path(__file__).resolve().parents[2];exp=root/'experiments/tcn';exp.mkdir(parents=True,exist_ok=True)
 # Target artifacts are generated separately by prepare_tcn_targets.py.
 plan=BASE_PLAN if a.target_cap is None else [(a.hidden_channels or 32,a.dropout if a.dropout is not None else .2,a.learning_rate or .001,a.batch_size or 128,a.target_cap)]
 for hidden,drop,lr,batch,cap in plan:
  capname='uncapped' if cap==0 else f'cap{cap}';name=f'tcn_h{hidden}_d{drop:g}_lr{lr:g}_b{batch}_{capname}_s{a.seed}';folder=exp/name;folder.mkdir(exist_ok=True)
  artifact=root/'data/processed/tcn_experiments'/f'{capname}_sequences.npz'
  if not artifact.exists(): raise FileNotFoundError(f'Missing isolated target artifact: {artifact}; run prepare_tcn_targets.py first')
  with np.load(artifact,allow_pickle=False) as z:xt,yt,xv,yv=z['X_train'],z['y_train'],z['X_validation'],z['y_validation']
  random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
  tr=DataLoader(TensorDataset(torch.from_numpy(xt),torch.from_numpy(yt)),batch_size=batch,shuffle=True);va=DataLoader(TensorDataset(torch.from_numpy(xv),torch.from_numpy(yv)),batch_size=batch)
  device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=TCNRegressor(18,hidden,4,3,drop).to(device);opt=torch.optim.AdamW(model.parameters(),lr=lr);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3);lossfn=nn.MSELoss();hist={'train_mse':[],'validation_mse':[]};best=float('inf');stale=0
  for epoch in range(a.epochs):
   model.train();tl=[]
   for xx,yy in tr:xx,yy=xx.to(device),yy.to(device);opt.zero_grad();loss=lossfn(model(xx),yy);loss.backward();opt.step();tl.append(loss.item())
   model.eval();vl=[];pred=[]
   with torch.no_grad():
    for xx,yy in va:pp=model(xx.to(device));vl.append(lossfn(pp,yy.to(device)).item());pred.extend(pp.cpu().numpy())
   v=float(np.mean(vl));hist['train_mse'].append(float(np.mean(tl)));hist['validation_mse'].append(v)
   if v<best:
    best=v;stale=0;torch.save({'model_state_dict':model.state_dict(),'config':{'hidden_channels':hidden,'num_levels':4,'kernel_size':3,'dropout':drop,'learning_rate':lr,'batch_size':batch,'target_cap':cap,'seed':a.seed}},folder/'best.pt');bestpred=np.asarray(pred)
   else:
    stale+=1
    if stale>=a.patience:break
  config={'name':name,'hidden_channels':hidden,'dropout':drop,'learning_rate':lr,'batch_size':batch,'target_cap':cap,'seed':a.seed,'epochs_completed':len(hist['train_mse'])};(folder/'config.json').write_text(json.dumps(config,indent=2));(folder/'history.json').write_text(json.dumps(hist,indent=2))
  result={**config,'validation_mae':float(mean_absolute_error(yv,bestpred)),'validation_rmse':float(mean_squared_error(yv,bestpred)**.5),'validation_r2':float(r2_score(yv,bestpred))};(folder/'validation_metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
 # Winner selection uses only validation MAE.
 rows=[json.loads(f.read_text()) for f in exp.glob('*/validation_metrics.json')];rows.sort(key=lambda z:z['validation_mae']);(exp/'validation_leaderboard.json').write_text(json.dumps(rows,indent=2));
 if rows:(exp/'selected_validation_model.json').write_text(json.dumps({'selection_metric':'validation_mae','winner':rows[0]},indent=2));print('Selected by validation MAE:',rows[0]['name'])
if __name__=='__main__':main()
