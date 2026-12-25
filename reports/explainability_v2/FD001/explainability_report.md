# FD001 explainability v2

No official test RUL labels are loaded or used. Test case selection uses model predictions only.

Verified model feature order (18 channels): `setting_1, setting_2, setting_3, sensor_2, sensor_3, sensor_4, sensor_6, sensor_7, sensor_8, sensor_9, sensor_10, sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_21`.
Mapping evidence: `{"corrected_test_channels_verified": true, "corrected_test_metadata": "reports/FD001/corrected_official_test/corrected_preprocessing_metadata.json", "model_feature_order": ["setting_1", "setting_2", "setting_3", "sensor_2", "sensor_3", "sensor_4", "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_10", "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15", "sensor_17", "sensor_21"], "saved_validation_metadata": "reports/explainability/FD001/dataset_metadata.json", "scaler_fitted_feature_order": ["setting_1", "setting_2", "setting_3", "sensor_2", "sensor_3", "sensor_4", "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15", "sensor_17", "sensor_20", "sensor_21"], "sensor_10_model_channel": 10, "sensor_10_source": "raw by name; not scaler-fitted", "sensor_20_source": "scaled but omitted from model input", "sequence_generator": "src/data/generate_sequences.py::FEATURES"}`.

XGBoost explanations use native exact TreeSHAP over temporal features in `latest`, `mean`, `std`, `min`, `max`, `slope` block order. Positive values raise prediction relative to expected value; negative values lower it.
LSTM/TCN explanations use Integrated Gradients with the per-time-position median training sequence as the reference and 16 trapezoidal integration steps. Positive values raise the prediction relative to that reference; negative values lower it.
Attributions describe model behavior and are not causal evidence.

The scaler is called with its fitted order, then transformed columns are assembled in the model order. `sensor_10` is inserted raw at its training channel because it was not scaler-fitted; scaled `sensor_20` is omitted because it was absent from model training inputs. Official-test explanations use the corrected saved sequences.

See the `validation/` and `official_test/` model subdirectories for global and individual attribution artifacts.
