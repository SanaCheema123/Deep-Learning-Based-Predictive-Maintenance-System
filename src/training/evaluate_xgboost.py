"""Validation and official FD001 test evaluation for a saved XGBoost baseline."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from src.models.xgboost_model import sequence_features
from src.training.evaluate_fd001_test import build_test_windows,nasa_phm_score
import joblib

def evaluate(y,pred):
 return {'mae':float(mean_absolute_error(y,pred)),'rmse':float(mean_squared_error(y,pred)**.5),'r2':float(r2_score(y,pred)),'nasa_phm_score':nasa_phm_score(y,pred)}

def main():
 try: from xgboost import XGBRegressor
 except ImportError: raise SystemExit('XGBoost missing; install with .venv\\Scripts\\python.exe -m pip install xgboost')
 root=Path(__file__).resolve().parents[2]; model=XGBRegressor();model.load_model(root/'models/xgboost_fd001.json'); out=root/'reports';out.mkdir(exist_ok=True)
 d=root/'data/processed'
 with np.load(d/'validation_FD001_sequences.npz',allow_pickle=False) as z:xv,yv=z['X'],z['y']
 pv=model.predict(sequence_features(xv)[0]); vm=evaluate(yv,pv);vm['split']='validation';(out/'xgboost_validation_metrics.json').write_text(json.dumps(vm,indent=2))
 pre=joblib.load(d/'fd001_preprocessor.joblib');xt,yt,ids=build_test_windows(root/'data/raw/test_FD001.txt',root/'data/raw/RUL_FD001.txt',pre);pt=model.predict(sequence_features(xt)[0]); tm=evaluate(yt,pt);tm.update(split='official_test',engines=len(ids));(out/'xgboost_official_test_metrics.json').write_text(json.dumps(tm,indent=2))
 df=pd.DataFrame({'engine_id':ids,'actual_rul':yt,'predicted_rul':pt,'absolute_error':np.abs(pt-yt)});df.to_csv(out/'xgboost_official_test_predictions.csv',index=False)
 fig,ax=plt.subplots();ax.scatter(yt,pt);ax.plot([min(yt),max(yt)],[min(yt),max(yt)],'r--');ax.set(xlabel='Actual RUL',ylabel='Predicted RUL',title='XGBoost FD001 official test');fig.savefig(out/'xgboost_actual_vs_predicted.png',dpi=150);plt.close(fig)
 fig,ax=plt.subplots();ax.scatter(ids,pt-yt);ax.axhline(0,color='black');ax.set(xlabel='Engine ID',ylabel='Predicted − actual RUL',title='XGBoost FD001 residuals');fig.savefig(out/'xgboost_residuals.png',dpi=150);plt.close(fig)
 comparison={'validation':{'lstm':json.loads((out/'lstm_validation_metrics.json').read_text()),'xgboost':vm},'official_test':{'lstm':json.loads((out/'fd001_official_test_metrics.json').read_text()),'xgboost':tm},'protocol':'Both use the existing engine-wise split, 30-cycle input, clipped training targets, and one final window per official test engine. Metrics are read from saved artifacts; no test tuning.'};(out/'lstm_xgboost_comparison.json').write_text(json.dumps(comparison,indent=2))
 lines=['# LSTM and XGBoost FD001 comparison','','Metrics are populated from saved runs only. No model is trained by this evaluator.','', '| Split | Model | MAE | RMSE | R² | NASA PHM score |','|---|---|---:|---:|---:|---:|']
 for split in ('validation','official_test'):
  for name,obj in comparison[split].items():lines.append(f"| {split} | {name} | {obj.get('mae','n/a')} | {obj.get('rmse','n/a')} | {obj.get('r2','n/a')} | {obj.get('nasa_phm_score','n/a')} |")
 (out/'lstm_xgboost_comparison.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'validation':vm,'official_test':tm},indent=2))
if __name__=='__main__':main()
