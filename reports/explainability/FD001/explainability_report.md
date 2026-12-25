# FD001 explainability report

Explanations use validation sequences only. No official test labels or official-test predictions were loaded.

- Validation input shape: `[4070, 30, 18]`; feature count: 18.
- Input features in array order: setting_1, setting_2, setting_3, sensor_2, sensor_3, sensor_4, sensor_6, sensor_7, sensor_8, sensor_9, sensor_10, sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_21.
- Individual cases: final validation window for the first, median, and last sorted validation engine IDs.
- Neural explainers: Integrated Gradients with the per-time-position median training sequence as baseline, 16 trapezoid steps.
- XGBoost explainer: native exact TreeSHAP via XGBoost `pred_contribs`; positive contributions raise prediction relative to expected value, negative contributions lower it.
- Neural IG positive values raise the prediction relative to the training-median baseline; negative values lower it.
- All values explain model outputs and are not causal evidence.

## Feature-order audit

The FD001 preprocessor metadata and actual sequence generator disagree: the generated model input uses `sensor_10` and omits `sensor_20`, while the preprocessor feature list does the reverse. The saved validation arrays and training sequence generator define what the checkpoints actually received, so all attribution labels here follow that generator order. This discrepancy is preserved and reported; no preprocessing artifact was changed.

## Model files

Each model subdirectory contains global importance CSVs, temporal or feature-by-time attribution tables, individual engine attribution CSVs, plots, and metadata.

## Limits

FD001 `sensor_10` is present in the sequence order even though it was identified as constant by preprocessing; it may therefore have little or no useful variation. Global importance values from SHAP and Integrated Gradients use different methods and should be compared by within-model normalized shares/ranks, not raw magnitudes.
