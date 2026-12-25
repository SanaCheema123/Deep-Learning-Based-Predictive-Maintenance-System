# FD001 LSTM diagnostic report

## Scope and data

This report summarizes the existing validation metrics and the saved official-test predictions for 100 engines. It does not retrain the model, modify the checkpoint, or alter predictions.

## Validation and official test

| Split | MAE (cycles) | RMSE (cycles) | R? |
|---|---:|---:|---:|
| Validation | 9.8013 | 13.8071 | 0.89045 |
| Official FD001 test | 24.3293 | 31.0846 | 0.44046 |

Official-test MAE is 2.48 times validation MAE. The split difference is confirmed; its cause is not established.

## Error by actual RUL range

| Actual RUL | Engines | MAE | RMSE | Mean signed residual |
|---|---:|---:|---:|---:|
| 0-25 | 19 | 36.748 | 41.404 | +35.381 |
| 26-50 | 14 | 33.365 | 38.735 | +32.729 |
| 51-75 | 10 | 29.564 | 34.141 | +24.152 |
| 76-100 | 24 | 19.088 | 21.325 | +12.222 |
| 101-125 | 22 | 7.885 | 12.944 | -3.729 |
| >125 | 11 | 30.942 | 39.070 | -30.942 |

Positive residual means overprediction; negative means underprediction. Errors are largest in the 0?25 and 26?50 ranges. The 101?125 range has the lowest MAE. The >125 group has 11 engines and mean residual ?30.942 cycles.

## Bias and distributions

Mean signed residual: +12.429 cycles; median: +12.113; sample standard deviation: 28.635. Overprediction occurred for 68 engines and underprediction for 32.
Residual quantiles (min, 25%, 50%, 75%, max): -85.627, -2.787, +12.113, +29.631, +69.141 cycles.
Actual RUL mean/median: 75.52/86.00; predicted RUL mean/median: 87.95/98.63 cycles.

## NASA PHM score

d=predicted-actual; underprediction d<0 uses expm1(-d/13), overprediction d>=0 uses expm1(d/10); implementation matches stated convention.
Saved aggregate score: 6779.1274. This is a sum across engines, so it depends on test-set size.

## 125-cycle training cap

The preprocessing metadata sets the training RUL cap to 125 cycles. 11 official test labels exceed 125, and their average signed residual is -30.942 cycles. This pattern makes the training cap a possible contributing factor to underprediction above 125; these results do not demonstrate that the cap caused the errors. The model output itself is not clamped to 125 in the LSTM forward method.

## Possible explanations and limitations

- Validation uses engines held out from the training trajectories; official test is a separate set with different engine-level outcomes. This distribution difference is plausible but not proven as the sole cause.
- The above-cap test labels cannot be represented in the capped training targets; the observed high-range underprediction is compatible with a cap effect, but sensor and trajectory variation may also contribute.
- Validation metrics are calculated over many windows, whereas official test metrics use one final window per engine. The evaluation units differ and should be considered when comparing scores.
- The reported metrics describe this checkpoint and these splits; they do not establish industrial performance or causal explanations.

## Recommendations

- Keep validation and official-test reporting separate and retain the per-engine records.
- For future experiments, compare capped and uncapped target training under a predeclared validation protocol; do not tune against the official test set.
- Report range-wise metrics and inspect engine-level errors alongside aggregate metrics.

## Diagnostic plots

- `fd001_diagnostic_actual_vs_predicted.png`
- `fd001_diagnostic_residual_distribution.png`
- `fd001_diagnostic_mae_by_range.png`
- `fd001_diagnostic_bias_by_range.png`