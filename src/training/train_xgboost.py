"""Explicit XGBoost training command. Importing this module never fits a model."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from src.models.xgboost_model import make_regressor,sequence_features

def main():
 p=argparse.ArgumentParser(); p.add_argument('--n-estimators',type=int,default=500); p.add_argument('--max-depth',type=int,default=5); p.add_argument('--learning-rate',type=float,default=.04); p.add_argument('--seed',type=int,default=42); p.add_argument('--early-stopping-rounds',type=int,default=30); a=p.parse_args()
 if min(a.n_estimators,a.max_depth,a.early_stopping_rounds)<1 or a.learning_rate<=0:p.error('hyperparameters must be positive')
 try: import xgboost
 except ImportError:p.error('XGBoost missing; install with .venv\\Scripts\\python.exe -m pip install xgboost')
 root=Path(__file__).resolve().parents[2]; data=root/'data/processed'
 def load(n):
  with np.load(data/n,allow_pickle=False) as z:return z['X'],z['y']
 xt,yt=load('train_FD001_sequences.npz'); xv,yv=load('validation_FD001_sequences.npz'); ft,names=sequence_features(xt); fv,_=sequence_features(xv)
 model=make_regressor(n_estimators=a.n_estimators,max_depth=a.max_depth,learning_rate=a.learning_rate,random_state=a.seed,early_stopping_rounds=a.early_stopping_rounds)
 model.fit(ft,yt,eval_set=[(fv,yv)],verbose=False); pred=model.predict(fv)
 out=root/'models';out.mkdir(exist_ok=True); model.save_model(out/'xgboost_fd001.json')
 config={'features':names,'config':vars(a),'best_iteration':int(getattr(model,'best_iteration',a.n_estimators-1))};(out/'xgboost_fd001_config.json').write_text(json.dumps(config,indent=2))
 metrics={'split':'validation','mae':float(mean_absolute_error(yv,pred)),'rmse':float(mean_squared_error(yv,pred)**.5),'r2':float(r2_score(yv,pred))};(root/'reports').mkdir(exist_ok=True);(root/'reports/xgboost_validation_metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
