# FD001 corrected official-test evaluation

Existing checkpoints were evaluated without retraining. Corrected test sequences were built with the fitted scaler in its original fitted feature order, then reassembled into the exact saved training-sequence channel order. The official RUL labels were loaded only after input preflight passed. Labels were not capped and predictions were not clipped.

## Results and old-to-corrected comparison

Original values are from the preserved official-test metrics and used the previously identified mismapped test inputs.

| Model | Metric | Original (mismapped inputs) | Corrected | Corrected − original | Relative change (%) |
|---|---|---:|---:|---:|---:|
| LSTM | mae | 24.329262 | 11.909062 | -12.420200 | -51.05% |
| LSTM | rmse | 31.084630 | 15.859783 | -15.224847 | -48.98% |
| LSTM | r2 | 0.440459 | 0.854342 | +0.413883 | +93.97% |
| LSTM | nasa_phm_score | 6779.127441 | 425.494523 | -6353.632919 | -93.72% |
| XGBoost | mae | 25.507996 | 11.129992 | -14.378004 | -56.37% |
| XGBoost | rmse | 31.100680 | 14.609657 | -16.491023 | -53.02% |
| XGBoost | r2 | 0.439881 | 0.876399 | +0.436518 | +99.24% |
| XGBoost | nasa_phm_score | 4223.024902 | 351.118586 | -3871.906317 | -91.69% |
| TCN baseline | mae | 40.013763 | 12.656085 | -27.357678 | -68.37% |
| TCN baseline | rmse | 47.892491 | 17.068754 | -30.823737 | -64.36% |
| TCN baseline | r2 | -0.328236 | 0.831289 | +1.159525 | +353.26% |
| TCN baseline | nasa_phm_score | 16230.312500 | 567.720018 | -15662.592482 | -96.50% |
| TCN selected | mae | 37.519543 | 11.878764 | -25.640779 | -68.34% |
| TCN selected | rmse | 45.997556 | 15.812199 | -30.185357 | -65.62% |
| TCN selected | r2 | -0.225208 | 0.855215 | +1.080423 | +479.74% |
| TCN selected | nasa_phm_score | 13976.264648 | 458.510483 | -13517.754165 | -96.72% |

## Rankings

| Metric | Original ranking | Corrected ranking | Changed? |
|---|---|---|---|
| mae | LSTM < XGBoost < TCN selected < TCN baseline | XGBoost < TCN selected < LSTM < TCN baseline | True |
| rmse | LSTM < XGBoost < TCN selected < TCN baseline | XGBoost < TCN selected < LSTM < TCN baseline | True |
| r2 | LSTM > XGBoost > TCN selected > TCN baseline | XGBoost > TCN selected > LSTM > TCN baseline | True |
| nasa_phm_score | XGBoost < LSTM < TCN selected < TCN baseline | XGBoost < LSTM < TCN selected < TCN baseline | False |

## Feature mapping and verification

Model input order: `setting_1, setting_2, setting_3, sensor_2, sensor_3, sensor_4, sensor_6, sensor_7, sensor_8, sensor_9, sensor_10, sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_21`.
Scaler fit/transform order: `setting_1, setting_2, setting_3, sensor_2, sensor_3, sensor_4, sensor_6, sensor_7, sensor_8, sensor_9, sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_20, sensor_21`. The scaler receives that exact order; named transformed columns are then selected/reassembled for model channels. Raw `sensor_10`, which was not a scaler fit feature, is inserted by name at model channel 10. `sensor_20` is scaled as part of the scaler input but omitted from the model sequence, matching training.
The corrected arrays have shape `(100, 30, 18)`, IDs match sorted raw test IDs, and all values are finite. Saved train and validation arrays were verified against the sequence generator’s named-column output. Checkpoint predictions repeated exactly, checkpoint hashes were unchanged, and XGBoost used the original six-block temporal feature extractor.

## Explainability implications

Existing FD001 Integrated Gradients explanations and XGBoost TreeSHAP explanations use validation arrays and the correct training sequence feature order. Their feature names do not need correction or regeneration for those validation explanations. They do not explain the prior mismapped official-test pipeline. No XAI artifact was changed. Any future explanation of corrected official-test predictions should be created separately using the corrected test arrays.

## Limitations and interpretation

The original prediction files and metrics remain unchanged and are labeled as results from the mismapped test inputs. The corrected results address input-channel alignment only; no retraining, tuning, calibration, or architecture change occurred. The metrics quantify this corrected evaluation path and do not establish whether the training feature list itself is the ideal canonical sensor set.

## Exact commands

Run from project root:

```powershell
.\.venv\Scripts\python.exe -m src.training.prepare_fd001_corrected_test
.\.venv\Scripts\python.exe -m src.training.evaluate_fd001_corrected_test
```
