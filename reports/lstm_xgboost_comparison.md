# LSTM and XGBoost FD001 comparison

Metrics are populated from saved runs only. No model is trained by this evaluator.

| Split | Model | MAE | RMSE | R² | NASA PHM score |
|---|---|---:|---:|---:|---:|
| validation | lstm | 9.801264762878418 | 13.80710631133051 | 0.8904513120651245 | n/a |
| validation | xgboost | 8.815930366516113 | 12.12263449964215 | 0.9155507683753967 | 10928.78125 |
| official_test | lstm | 24.329261779785156 | 31.084629826101857 | 0.44045907258987427 | 6779.12744140625 |
| official_test | xgboost | 25.50799560546875 | 31.100680367733716 | 0.43988102674484253 | 4223.02490234375 |