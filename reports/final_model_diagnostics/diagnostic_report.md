# FD001 final model diagnostic audit

Read-only analysis of saved predictions and artifacts. No model was trained and no existing artifact was rewritten.

## Alignment and selected checkpoint

All four files have 100 rows. Engine order and actual labels match across all models: True / True.
Selected checkpoint: `experiments\tcn\tcn_h32_d0.1_lr0.001_b64_cap125_s42\best.pt`. Recomputed predictions match CSV: True (max difference 1.86e-06).

## Prediction error

| Model | MAE | Bias (pred − actual) | Residual SD | Over | Under |
|---|---:|---:|---:|---:|---:|
| LSTM | 24.3293 | 12.4289 | 28.4917 | 68 | 32 |
| XGBoost | 25.5080 | 4.9440 | 30.7052 | 52 | 48 |
| Baseline TCN | 40.0138 | -31.4392 | 36.1285 | 23 | 77 |
| Selected TCN | 37.5195 | -33.2861 | 31.7461 | 18 | 82 |

## MAE by actual RUL band

| Model | 0–30 | 31–60 | 61–100 | 101–125 | Above 125 |
|---|---:|---:|---:|---:|---:|
| LSTM | 36.189 (n=25) | 27.402 (n=14) | 22.526 (n=28) | 7.885 (n=22) | 30.942 (n=11) |
| XGBoost | 39.387 (n=25) | 27.915 (n=14) | 10.309 (n=28) | 17.687 (n=22) | 45.230 (n=11) |
| Baseline TCN | 17.205 (n=25) | 14.707 (n=14) | 37.199 (n=28) | 62.068 (n=22) | 87.118 (n=11) |
| Selected TCN | 10.662 (n=25) | 13.593 (n=14) | 37.796 (n=28) | 59.606 (n=22) | 84.135 (n=11) |

## Findings and limits

Confirmed: all models were compared against the same 100 engine IDs in the same order and identical actual RUL values. The selected TCN CSV reproduces from the selected checkpoint and official test window builder.
Confirmed: the selected model was trained with targets capped at 125. Its stored validation MAE is measured on the capped validation target sequences. The official test labels are the separate NASA RUL labels. The final-window evaluation protocol matches the other official-test evaluators.
Confirmed: all four official-test evaluators import the same shared NASA PHM function. Recomputed values are included in diagnostics.json for comparison with saved metrics; small differences reflect saved CSV prediction precision versus in-memory float32 scoring.
Confirmed: StandardScaler was fitted on a named-column training DataFrame and the test helper passes the same ordered feature values as a NumPy array. Any feature-name warning is caused by the input container losing column names; the measured transformed values are numerically equal to DataFrame transformation within 1e-12.
Confirmed: the validation target array has 4070 sliding-window samples, all capped at 125; 38.6% equal the cap. The official test contains 100 final-window labels, 11 of which exceed 125 (maximum 145). The selected TCN predicts at most 62.72 on test and has bias -33.29 cycles, with 82 underpredictions and 18 overpredictions.
The selected checkpoint's validation predictions themselves range from -4.24 to 163.33 (mean 87.09), despite the validation targets being capped at 125. Thus, cap 125 is a target transformation, not an inference-time prediction ceiling; it cannot by itself explain the test prediction maximum of 62.72.
Potential explanations, not demonstrated root causes: validation comprises many windows from held-out training engines, while test contains one final window per engine and separate end-of-life labels; the sample composition differs. The cap removes distinctions above 125 from training and validation targets, including all 11 test labels above 125. In addition, the selected checkpoint's test predictions occupy a substantially lower range than the actual labels. This may reflect learned regression-to-the-mean or a domain/input shift; the audit does not establish which mechanism caused it.
The simple target summaries show validation mean 86.30 (capped) versus test mean 75.52 (uncapped) and different sample counts; a marginal mean difference alone does not explain the TCN's downward bias. Band errors show good selected-TCN MAE for actual RUL ≤60 (10.66 and 13.59) but much larger errors for 61–100 (37.80), 101–125 (59.61), and >125 (84.13). This supports a high-RUL prediction compression pattern, not a causal attribution.
The official test set must remain reserved for reporting. If further modeling is authorized, use engine-wise validation diagnostics and compare validation folds or calibration behavior without selecting changes based on official-test outcomes.

## Plot files

- `rul_distributions.png`
- `mae_by_rul_band.png`
- `actual_vs_predicted_by_model.png`
