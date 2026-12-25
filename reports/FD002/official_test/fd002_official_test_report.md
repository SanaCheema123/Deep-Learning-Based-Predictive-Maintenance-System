# FD002 official test evaluation

All three saved checkpoints were evaluated using the saved `(259, 30, 24)` test sequences and the saved FD002 feature order. No scaler was fitted or updated. The official test labels were used only here for evaluation and were not capped.

## Official test results

| Model | MAE | RMSE | R² | NASA PHM | Bias | Residual SD | Over | Under |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 18.4486 | 27.7372 | 0.7340 | 16473.8457 | -9.8505 | 25.9292 | 106 | 153 |
| XGBoost | 17.5191 | 26.5411 | 0.7564 | 7387.7675 | -8.1944 | 25.2444 | 108 | 151 |
| TCN | 19.3640 | 28.8854 | 0.7115 | 12877.0298 | -10.2639 | 27.0004 | 107 | 152 |

## Actual RUL and target handling

Official actual RUL was left uncapped: min 6, max 194, mean 81.185, median 80.0 cycles. Training and validation targets were capped at 125; test labels were not. No predictions were clipped.
The saved test engine IDs are exactly 1–259 in ascending order, and the official RUL file has 259 rows. This audit uses the standard C-MAPSS convention that row *k* in the RUL vector corresponds to test engine ID *k* (one-based); an independent loader implementation documents the same mapping at [cmapss_loader.py](https://github.com/IEEE-IES-Industrial-AI-Lab/Industrial-Predictive-Maintenance/blob/main/datasets/cmapss_loader.py).

## Validation versus test

Validation metrics use capped training-derived validation targets; official-test metrics use uncapped NASA RUL labels. Differences are useful indicators of generalization but are not a perfectly like-for-like target comparison, especially for test engines whose RUL exceeds 125.

| Model | Validation MAE | Test MAE | Difference | Validation RMSE | Test RMSE | Validation R² | Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 11.3637 | 18.4486 | +7.0849 | 15.1763 | 27.7372 | 0.8681 | 0.7340 |
| XGBoost | 10.9662 | 17.5191 | +6.5529 | 15.3959 | 26.5411 | 0.8642 | 0.7564 |
| TCN | 12.9344 | 19.3640 | +6.4296 | 16.7641 | 28.8854 | 0.8390 | 0.7115 |

The validation-to-test change should be read with the target-cap difference in mind. The table does not identify a cause for any gap.

## MAE by actual RUL band

| Model | 0–30 | 31–60 | 61–100 | 101–125 | Above 125 |
|---|---:|---:|---:|---:|---:|
| LSTM | 3.799 (n=61) | 8.512 (n=41) | 16.691 (n=65) | 10.504 (n=35) | 48.155 (n=57) |
| XGBoost | 3.180 (n=61) | 10.939 (n=41) | 14.562 (n=65) | 9.421 (n=35) | 45.942 (n=57) |
| TCN | 4.680 (n=61) | 10.999 (n=41) | 15.257 (n=65) | 11.201 (n=35) | 50.792 (n=57) |

## Comparison and limitations

XGBoost has the lowest MAE and RMSE, highest R², lowest NASA PHM score, smallest absolute signed bias, and lowest residual standard deviation on this test cohort. LSTM has lower MAE than XGBoost in the 31–60 RUL band. All three models underpredict more engines than they overpredict, and errors are largest above 125 cycles (57 engines). This makes XGBoost the strongest aggregate result here, while leaving the mid-range LSTM result and model-specific operating behavior visible.
No model is universally best: metrics summarize different error properties, and the comparison covers one official test cohort. Review the residual bias and RUL-band chart alongside aggregate metrics. No retuning or model selection was performed on this test set.
The RUL ordering is a documented dataset convention matched to sorted IDs; the raw label vector itself has no embedded engine IDs. Thus, row alignment is convention-based rather than independently encoded in the label file. The test set contains one final-window input per engine, and preprocessing/scaling was inherited from the training-only FD002 artifacts.

## Plot files

- `actual_vs_predicted.png`
- `residual_distribution.png`
- `mae_by_actual_rul_band.png`
- `model_comparison.png`
