# FD002 explainability report

Explanations use validation sequences only. No official test labels or official-test predictions were loaded.

- Validation input shape: `[10295, 30, 24]`; feature count: 24.
- Input features in array order: setting_1, setting_2, setting_3, sensor_1, sensor_2, sensor_3, sensor_4, sensor_5, sensor_6, sensor_7, sensor_8, sensor_9, sensor_10, sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_16, sensor_17, sensor_18, sensor_19, sensor_20, sensor_21.
- Individual cases: final validation window for the first, median, and last sorted validation engine IDs.
- Neural explainers: Integrated Gradients with the per-time-position median training sequence as baseline, 16 trapezoid steps.
- XGBoost explainer: native exact TreeSHAP via XGBoost `pred_contribs`; positive contributions raise prediction relative to expected value, negative contributions lower it.
- Neural IG positive values raise the prediction relative to the training-median baseline; negative values lower it.
- All values explain model outputs and are not causal evidence.

## Model files

Each model subdirectory contains global importance CSVs, temporal or feature-by-time attribution tables, individual engine attribution CSVs, plots, and metadata.

## Limits

FD002 input values are transformed with the saved training-fitted setting scaler and per-inferred-regime sensor scalers; attributions are in this transformed input space. The six regime assignments are inferred from operating settings, not ground-truth labels. Global importance values from SHAP and Integrated Gradients use different methods and should be compared by within-model normalized shares/ranks, not raw magnitudes.
