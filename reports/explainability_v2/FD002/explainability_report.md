# FD002 explainability v2

No official test RUL labels are loaded or used. Test case selection uses model predictions only.

Verified model feature order (24 channels): `setting_1, setting_2, setting_3, sensor_1, sensor_2, sensor_3, sensor_4, sensor_5, sensor_6, sensor_7, sensor_8, sensor_9, sensor_10, sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_16, sensor_17, sensor_18, sensor_19, sensor_20, sensor_21`.
Mapping evidence: `{"existing_validation_xai_mapping_matches": true, "feature_order_json_matches": true, "preprocessor_feature_order": ["setting_1", "setting_2", "setting_3", "sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5", "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_10", "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15", "sensor_16", "sensor_17", "sensor_18", "sensor_19", "sensor_20", "sensor_21"], "saved_test_sequence_used": "data/processed/FD002/sequences/X_test.npy", "sequence_metadata_matches": true}`.

XGBoost explanations use native exact TreeSHAP over temporal features in `latest`, `mean`, `std`, `min`, `max`, `slope` block order. Positive values raise prediction relative to expected value; negative values lower it.
LSTM/TCN explanations use Integrated Gradients with the per-time-position median training sequence as the reference and 16 trapezoidal integration steps. Positive values raise the prediction relative to that reference; negative values lower it.
Attributions describe model behavior and are not causal evidence.

The existing FD002 validation explanations were audited and found to match the saved preprocessor/sequence order, so they were not regenerated. New v2 artifacts here explain official-test sequences only.

New v2 attribution files are under `official_test/`; existing validation explanations were audited and retained in the original explainability directory.
