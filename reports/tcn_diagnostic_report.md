# TCN FD001 diagnostic audit

No model was retrained. Existing checkpoints and prediction CSVs were read only.

## Confirmed implementation checks

- `evaluate_tcn.py` loads `models/tcn_fd001_best.pt`; `train_tcn.py` overwrites that path whenever validation MSE improves. History minimum is epoch 11, consistent with best-validation checkpoint selection.
- Official test has 100 rows and matches LSTM and XGBoost engine IDs, ordering, and actual RUL labels exactly.
- Shared `build_test_windows` creates one final 30-cycle window per engine using the saved preprocessor feature order (18 features) and scaler.
- Training target is clipped at 125 in preprocessing; validation NPZ targets therefore use capped targets. Official test labels from `RUL_FD001.txt` remain uncapped.
- StandardScaler warnings arise because the saved scaler was fit with named DataFrame features but evaluation passes a NumPy matrix selected by `preprocessor[feature_columns]`. Order is explicit and consistent. This is a warning/no-name issue, not evidence of mismatch; DataFrame transform with those columns would remove it.

## TCN official test profile

Prediction mean 44.081, sample SD 12.582, min 10.205, max 68.598 cycles.
Mean residual (prediction ? actual) is -31.439 cycles; sample SD 36.311; overpredictions 23, underpredictions 77. Residual quantiles (min, 25%, median, 75%, max): -106.17, -62.28, -35.09, -3.30, +41.15 cycles.

| Actual RUL | Engines | MAE | RMSE | Mean bias |
|---|---:|---:|---:|---:|
| 0-25 | 19 | 20.48 | 24.11 | +18.87 |
| 26-50 | 14 | 11.20 | 13.36 | -3.93 |
| 51-75 | 10 | 14.41 | 15.28 | -13.61 |
| 76-100 | 24 | 41.15 | 42.10 | -41.15 |
| 101-125 | 22 | 62.07 | 62.63 | -62.07 |
| >125 | 11 | 87.12 | 87.72 | -87.12 |

## Metric comparison

| Model | Validation MAE | Test MAE | Test RMSE | Test R? | Test PHM |
|---|---:|---:|---:|---:|---:|
| TCN | 10.93 | 40.01 | 47.89 | -0.328 | 16230.31 |
| LSTM | 9.80 | 24.33 | 31.08 | 0.440 | 6779.13 |
| XGBoost | 8.82 | 25.51 | 31.10 | 0.440 | 4223.02 |

The TCN prediction range is compressed (maximum 68.60) while 11 official labels exceed 125; errors become severe above 76 cycles. Bias is strongly negative overall. Validation uses many capped per-cycle windows while test uses one final window per engine and uncapped RUL labels, so the aggregate MAEs are not directly identical estimands. That difference alone does not fully explain the observed gap.

## Confirmed bugs

- No confirmed feature ordering, engine alignment, or scaler-fit leakage bug found.
- No evaluator selection bug found: the checkpoint path is the best-validation checkpoint.
- The scaler feature-name warning is a usability issue, not a demonstrated numerical inconsistency.

## Possible causes (hypotheses)

- The 125-cycle cap may contribute to compressed predictions for engines whose official RUL is above 125; this is compatible with observed errors, but causality is not proven.
- Validation windows and official test final windows differ in aggregation and operating context.
- TCN optimization/generalization may be poor for this configuration; the strongly negative test R? and systematic underprediction support investigating this, not any single cause.

## Recommendation

Correct no data-pipeline bug based on current evidence. Before changing architecture, tune training choices in a controlled, validation-only experiment (learning rate, receptive field/levels, loss and target strategy), retaining official test as final holdout. Consider reporting validation at one final window per engine for a closer protocol match. Do not tune against official-test outcomes.

## Plots

- `tcn_prediction_residual_distributions.png`
- `tcn_mae_by_rul_range.png`