# FD002 validation model comparison

Models were trained only on FD002 train sequences. Validation data was used for early stopping/model selection. Official FD002 test RUL labels were not loaded.

| Model | MAE | RMSE | R² | NASA PHM | Best epoch / iteration | Checkpoint |
|---|---:|---:|---:|---:|---:|---|
| LSTM | 11.363661 | 15.176281 | 0.868072 | 65780.640625 | 11 | `models\FD002\lstm\best.pt` |
| XGBoost | 10.966218 | 15.395872 | 0.864227 | 64339.937500 | 266 | `models\FD002\xgboost\best.json` |
| TCN | 12.934419 | 16.764056 | 0.839023 | 61055.710938 | 9 | `models\FD002\tcn\best.pt` |

Selection was based on validation MSE for LSTM and TCN, and validation RMSE/early stopping for XGBoost. No official test evaluation was performed.
