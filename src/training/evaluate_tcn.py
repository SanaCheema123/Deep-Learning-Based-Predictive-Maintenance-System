"""Evaluate a manually trained TCN on validation and official FD001 test data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from src.models.tcn_model import TCNRegressor
from src.training.evaluate_fd001_test import build_test_windows,nasa_phm_score
import joblib

def metrics(y,p):return {'mae':float(mean_absolute_error(y,p)),'rmse':float(mean_squared_error(y,p)**.5),'r2':float(r2_score(y,p)),'nasa_phm_score':nasa_phm_score(y,p)}
def main():
 root=Path(__file__).resolve().parents[2];ckpt=torch.load(root/'models/tcn_fd001_best.pt',map_location='cpu',weights_only=False);c=ckpt['config'];model=TCNRegressor(18,c['hidden_channels'],c['num_levels'],c['kernel_size'],c['dropout']);model.load_state_dict(ckpt['model_state_dict']);model.eval();out=root/'reports';out.mkdir(exist_ok=True);data=root/'data/processed'
 with np.load(data/'validation_FD001_sequences.npz',allow_pickle=False) as z:xv,yv=z['X'],z['y']
 with torch.no_grad():pv=model(torch.from_numpy(xv)).numpy()
 vm=metrics(yv,pv);vm['split']='validation';(out/'tcn_validation_metrics.json').write_text(json.dumps(vm,indent=2))
 pre=joblib.load(data/'fd001_preprocessor.joblib');xt,yt,ids=build_test_windows(root/'data/raw/test_FD001.txt',root/'data/raw/RUL_FD001.txt',pre)
 with torch.no_grad():pt=model(torch.from_numpy(xt)).numpy()
 tm=metrics(yt,pt);tm.update(split='official_test',engines=len(ids));df=pd.DataFrame({'engine_id':ids,'actual_rul':yt,'predicted_rul':pt,'absolute_error':np.abs(pt-yt)});df.to_csv(out/'tcn_official_test_predictions.csv',index=False);(out/'tcn_official_test_metrics.json').write_text(json.dumps(tm,indent=2))
 fig,ax=plt.subplots();ax.scatter(yt,pt);lo=min(float(yt.min()),float(pt.min()));hi=max(float(yt.max()),float(pt.max()));ax.plot([lo,hi],[lo,hi],'r--');ax.set(xlabel='Actual RUL',ylabel='Predicted RUL',title='TCN FD001 official test');fig.savefig(out/'tcn_actual_vs_predicted.png',dpi=150);plt.close(fig)
 fig,ax=plt.subplots();ax.scatter(ids,pt-yt);ax.axhline(0,color='black');ax.set(xlabel='Engine ID',ylabel='Predicted − actual RUL',title='TCN FD001 residuals');fig.savefig(out/'tcn_residuals.png',dpi=150);plt.close(fig)
 comparison={'validation':{'lstm':json.loads((out/'lstm_validation_metrics.json').read_text()),'xgboost':json.loads((out/'xgboost_validation_metrics.json').read_text()),'tcn':vm},'official_test':{'lstm':json.loads((out/'fd001_official_test_metrics.json').read_text()),'xgboost':json.loads((out/'xgboost_official_test_metrics.json').read_text()),'tcn':tm},'protocol':'Existing engine split and 30-cycle sequences; official predictions use one final window for each engine and shared PHM function.'};(out/'lstm_xgboost_tcn_comparison.json').write_text(json.dumps(comparison,indent=2))
 lines=['# FD001 model comparison: LSTM, XGBoost and TCN','','Metrics are read from saved runs; evaluation does not train models.','', '| Split | Model | MAE | RMSE | R² | NASA PHM score |','|---|---|---:|---:|---:|---:|']
 for split in ('validation','official_test'):
  for name,v in comparison[split].items():lines.append(f"| {split} | {name} | {v.get('mae','n/a')} | {v.get('rmse','n/a')} | {v.get('r2','n/a')} | {v.get('nasa_phm_score','n/a')} |")
 (out/'lstm_xgboost_tcn_comparison.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'validation':vm,'official_test':tm},indent=2))
if __name__=='__main__':main()
