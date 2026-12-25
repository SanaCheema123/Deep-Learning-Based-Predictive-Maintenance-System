"""Official-test-only evaluation for the checkpoint already selected by validation MAE."""
from pathlib import Path
import json
import numpy as np,pandas as pd,torch,joblib
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from src.models.tcn_model import TCNRegressor
from src.training.evaluate_fd001_test import build_test_windows,nasa_phm_score

def main():
 root=Path(__file__).resolve().parents[2];exp=root/'experiments/tcn';selection=json.loads((exp/'selected_validation_model.json').read_text())['winner'];folder=exp/selection['name'];ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);c=ck['config'];model=TCNRegressor(18,c['hidden_channels'],c['num_levels'],c['kernel_size'],c['dropout']);model.load_state_dict(ck['model_state_dict']);model.eval();pre=joblib.load(root/'data/processed/fd001_preprocessor.joblib');x,y,ids=build_test_windows(root/'data/raw/test_FD001.txt',root/'data/raw/RUL_FD001.txt',pre)
 with torch.no_grad():pred=model(torch.from_numpy(x)).numpy()
 from src.training.evaluate_tcn import metrics
 report=metrics(y,pred);report.update(split='official_test_after_validation_selection',engines=len(ids),selected_experiment=selection['name']);out=root/'reports/tcn_selected_official_test';out.mkdir(parents=True,exist_ok=True);pd.DataFrame({'engine_id':ids,'actual_rul':y,'predicted_rul':pred,'absolute_error':np.abs(pred-y)}).to_csv(out/'predictions.csv',index=False);(out/'metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
