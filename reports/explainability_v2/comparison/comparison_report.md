# Cross-dataset explainability comparison

Feature shares are normalized among sensor features within each model. FD001 values are newly generated v2 validation explanations; FD002 validation values come from existing v1 explanations whose mapping audit passed. Raw SHAP and Integrated Gradients magnitudes are not compared across methods.

## Common top-five sensors by model family

- **LSTM:** sensor_11, sensor_4
- **XGBoost:** sensor_11, sensor_4
- **TCN:** sensor_12, sensor_15

## Dataset-specific and model-specific top-five sensors

- **LSTM:** FD001-only top-five: sensor_13, sensor_14, sensor_7; FD002-only top-five: sensor_15, sensor_2, sensor_9. FD001 top-five: sensor_11, sensor_13, sensor_14, sensor_4, sensor_7. FD002 top-five: sensor_11, sensor_4, sensor_15, sensor_2, sensor_9.
- **XGBoost:** FD001-only top-five: sensor_14, sensor_3, sensor_9; FD002-only top-five: sensor_15, sensor_2, sensor_8. FD001 top-five: sensor_11, sensor_4, sensor_9, sensor_3, sensor_14. FD002 top-five: sensor_11, sensor_15, sensor_4, sensor_2, sensor_8.
- **TCN:** FD001-only top-five: sensor_13, sensor_14, sensor_8; FD002-only top-five: sensor_11, sensor_17, sensor_4. FD001 top-five: sensor_12, sensor_14, sensor_13, sensor_8, sensor_15. FD002 top-five: sensor_11, sensor_4, sensor_15, sensor_12, sensor_17.

TCN FD001 family importance averages the baseline and selected TCN sensor shares; their per-checkpoint rows remain separate in the CSV. LSTM, XGBoost, and TCN can emphasize different sensors because they use different model structures and attribution methods.

These are model attribution summaries, not causal evidence. FD001’s `sensor_10` is constant in training and appears as a raw channel in the learned model; it is not scaler-fitted. FD001 test explanations use corrected inputs. FD002 test explanations use its saved, consistent input mapping. Test actual RUL labels were not read for selecting cases or generating attributions.
