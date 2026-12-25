# Verified FD001 LSTM vs XGBoost comparison

Comparison uses saved metrics and prediction CSVs only. Neither model was retrained and checkpoints/predictions were not changed.

## Pipeline verification

- Both official-test CSVs contain the same 100 engine IDs in the same order and identical official actual RUL labels.
- Preprocessing metadata holds the fitted scaler and feature order. The preprocessing script fits the scaler on training rows only; validation and test use transform only.
- Validation uses the existing 30-cycle sequences. Official test uses one final 30-cycle window per engine and the same 18 ordered features. XGBoost derives 108 statistics from those windows.
- Scaler warnings occur because StandardScaler was fitted with named columns but is passed NumPy arrays at transform. Test inputs are selected in saved feature order. The warning is avoidable by passing a DataFrame with those column names; it does not by itself prove a mismatch.
- XGBoost imports the exact PHM function used by LSTM: `d = prediction - actual`; underprediction (`d < 0`) uses `expm1(-d/13)`, overprediction uses `expm1(d/10)`. Both are summed across examples.

## Validation

| Model | MAE | RMSE | R? | PHM score |
|---|---:|---:|---:|---:|
| LSTM | 9.8013 | 13.8071 | 0.89045 | Not saved for validation |
| XGBoost | 8.8159 | 12.1226 | 0.91555 | 10928.7812 |

## Official test

| Model | MAE | RMSE | R? | PHM score | Mean bias | Median bias | Over | Under | Residual SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 24.3293 | 31.0846 | 0.44046 | 6779.1274 | +12.429 | +12.113 | 68 | 32 | 28.635 |
| XGBoost | 25.5080 | 31.1007 | 0.43988 | 4223.0249 | +4.944 | +2.443 | 52 | 48 | 30.860 |

XGBoost has slightly higher test MAE and essentially equal RMSE/R? in these saved results. Its aggregate PHM score is lower, reflecting the asymmetric score?s sensitivity to error direction and magnitude. LSTM shows stronger positive bias; XGBoost is closer to zero mean bias but has a slightly wider residual standard deviation. These are descriptive comparisons, not proof of general superiority.

## Residual distributions

| Model | Min | 25% | Median | 75% | Max |
|---|---:|---:|---:|---:|---:|
| LSTM | -85.627 | -2.787 | +12.113 | +29.631 | +69.141 |
| XGBoost | -58.710 | -15.514 | +2.443 | +26.497 | +62.865 |

## Limitations

- The comparison is based on one saved checkpoint per model and one official FD001 test set.
- Saved validation metrics are not necessarily generated using the same per-engine aggregation as official test.
- The feature-name warning is worth cleaning up for clearer pipeline validation, although current order is explicitly taken from preprocessing metadata.
- No causal conclusions or fabricated metrics are included.