# FD001 feature-order forensic audit

## Conclusion

The discrepancy is real and affects the FD001 **official-test input mapping**. It does not make the train and validation sequences internally inconsistent: both use the same sequence-generator feature order, and the saved training/validation arrays match the processed CSV columns selected by that generator. However, the FD001 official-test helper transforms and returns columns in the preprocessor/scaler order, which is different at channels 10–16. The LSTM, XGBoost, baseline TCN, and selected TCN test pipelines all use that helper.

The fitted scaler itself is not internally misordered. Its `feature_names_in_` matches the columns it receives at fit and transform time. The mismatch is between that scaler/preprocessor order and the order the sequence generator used to create model-training arrays.

## Exact feature orders

Raw FD001 has 26 columns: `engine_id`, `cycle`, `setting_1`, `setting_2`, `setting_3`, then `sensor_1` through `sensor_21`.

**Order actually used in saved train and validation sequence arrays** (`src/data/generate_sequences.py:9`, selected by column name at line 22):

```text
0  setting_1
1  setting_2
2  setting_3
3  sensor_2
4  sensor_3
5  sensor_4
6  sensor_6
7  sensor_7
8  sensor_8
9  sensor_9
10 sensor_10
11 sensor_11
12 sensor_12
13 sensor_13
14 sensor_14
15 sensor_15
16 sensor_17
17 sensor_21
```

**Order saved in `fd001_preprocessor.joblib` and used by the scaler** (`src/data/preprocess_dataset.py:55–60`, scaler fit at lines 133–145):

```text
0  setting_1
1  setting_2
2  setting_3
3  sensor_2
4  sensor_3
5  sensor_4
6  sensor_6
7  sensor_7
8  sensor_8
9  sensor_9
10 sensor_11
11 sensor_12
12 sensor_13
13 sensor_14
14 sensor_15
15 sensor_17
16 sensor_20
17 sensor_21
```

The lists match at indices 0–9 and 17. They differ at indices 10–16 as follows:

| Model input channel | Training/validation sequence meaning | Official-test helper meaning |
|---:|---|---|
| 10 | `sensor_10` (raw, constant) | scaled `sensor_11` |
| 11 | scaled `sensor_11` | scaled `sensor_12` |
| 12 | scaled `sensor_12` | scaled `sensor_13` |
| 13 | scaled `sensor_13` | scaled `sensor_14` |
| 14 | scaled `sensor_14` | scaled `sensor_15` |
| 15 | scaled `sensor_15` | scaled `sensor_17` |
| 16 | scaled `sensor_17` | scaled `sensor_20` |

## Pipeline trace and artifact checks

1. **Raw data and constants.** FD001 raw columns are named in `src/training/evaluate_fd001_test.py:13` and correspond to the 26-column NASA layout. A read-only scan of `train_FD001.txt` found `sensor_10` has exactly one unique value, `1.3`; `sensor_20` has 120 unique values.
2. **Preprocessor selection.** `src/data/preprocess_dataset.py:49–60` detects constant sensors, then retains settings plus sensors not in the detected constant list. The saved preprocessor lists `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, and `sensor_19` as constant. `sensor_20` is retained.
3. **Scaler fit and transform.** The preprocessor builds `train_features` and `val_features` from its ordered `feature_columns` at lines 133–135, fits on the training DataFrame at line 138, and transforms validation using the same feature list at line 141. Read-only inspection confirmed `scaler.feature_names_in_` exactly equals the saved `feature_columns`. `sensor_10` is not passed to the scaler; `sensor_20` is.
4. **Processed CSV.** The scaler assignments at lines 144–145 replace only the columns in `feature_columns`. The CSV retains the original raw column layout, so the excluded `sensor_10` column remains present at its raw constant value; `sensor_20` contains its scaled value.
5. **Sequence selection.** `src/data/generate_sequences.py:9` uses a separate hard-coded exclusion set `{1, 5, 16, 18, 19, 20}`. At line 22 it selects `engine[FEATURES]` by **column name**, not by position. This accidentally includes `sensor_10` and omits retained `sensor_20`. Lines 27–37 create cycle-ending windows, and line 50 saves `X`, `y`, and `engine_id` in the NPZ files.
6. **Saved-array verification.** For both saved train and validation arrays, the last timestep of every sequence exactly equals the corresponding sorted processed-CSV row selected by the generator’s `FEATURES` list. The arrays are `(16561, 30, 18)` for train and `(4070, 30, 18)` for validation. Channel 10 exactly matches the processed CSV’s `sensor_10`; channel 16 exactly matches `sensor_17`, not `sensor_20`. This confirms the actual saved model input mapping independently of the metadata.
7. **Training and model interpretation.** `train_lstm.py:24,28` loads these arrays and constructs the LSTM from `X.shape[-1]`. `train_tcn.py:17,19` does the same for the baseline TCN. `train_xgboost.py:16` feeds the same arrays to `sequence_features`; that extractor (`src/models/xgboost_model.py:4–15`) produces `latest`, `mean`, `std`, `min`, `max`, and `slope` blocks in array-channel order. For the selected TCN, `prepare_tcn_targets.py:14–16` copies the original train/validation `X` arrays into the target-cap artifact, and `tune_tcn.py:27–29` loads those copied `X` arrays. Thus it inherits the same input order. Model weights themselves are index-based and do not carry sensor names.
8. **Official-test construction.** `src/training/evaluate_fd001_test.py:27` selects `preprocessor["feature_columns"]`; line 33 passes that ordered subset to the saved scaler; lines 35–37 retain the final window in that order. Thus scaler fit/transform order is consistent with itself, but not with the sequence model input order. `evaluate_xgboost.py:24`, `evaluate_tcn.py:21`, `evaluate_fd001_test.py:42`, and `evaluate_selected_tcn_test.py:10` use this helper for official-test evaluation. XGBoost then applies the same temporal-statistics transform to the mismapped test channels.
9. **Explainability mapping.** `src/explainability/generate_explanations.py:21,305–310` maps FD001 validation inputs using `generate_sequences.FEATURES`, which is the correct mapping for the arrays used to train and validate the models. Its XGBoost mapping applies each temporal-statistic block to those same feature names (`:91,202–204,261`). Existing Integrated Gradients and TreeSHAP artifacts therefore describe validation-time model inputs with the sequence-generator names, not the preprocessor names. They do not explain the mismapped official-test inputs.

## Confirmed impact versus unknown magnitude

**Confirmed:** LSTM, XGBoost, baseline TCN, and selected TCN training/validation arrays use the sequence-generator mapping consistently. Their validation predictions and validation metrics refer to those inputs. XGBoost’s six temporal-statistic blocks inherit that mapping.

**Confirmed:** The official-test input path supplies a different meaning to channels 10–16. This is a train/test input-semantic mismatch for all four FD001 official-test evaluations. Existing prediction CSVs and metric files were not changed by this audit.

**Confirmed:** Existing validation Integrated Gradients and SHAP explanations follow the actual training/validation array order. They are correctly mapped for those arrays. The XAI report’s warning about the discrepancy is accurate; its explanations should not be described as explanations of the official-test pipeline.

**Not established:** This audit does not quantify how much the mismatch changed any official-test prediction or score. The saved official metrics were calculated from the saved predictions against their labels; that arithmetic is not invalidated. But those scores are based on the mismapped test inputs and should be treated as provisional measures of the current evaluation path, not as a clean train/test feature-consistent benchmark. Validation metrics remain representative of the saved train/validation pipeline.

## FD002 comparison

FD002 is consistent. `preprocess_fd002.py:65` constructs `feature_order`; `generate_fd002_sequences.py:59` loads that saved order and uses `engine[features]` for train/validation at line 18 and test at lines 69–72. Its test transformation uses those same saved setting and sensor feature lists. Read-only checks confirmed the preprocessor, feature-order JSON, and sequence metadata orders agree, and that the last timestep of every saved train and validation sequence matches its processed CSV row under that order. FD002 has 24 features and no corresponding index-order discrepancy was found.

## Recommended corrective action

For the **existing FD001 checkpoints**, create a corrected official-test input builder that reproduces the training sequence-generator order exactly: use the fitted scaler only for columns it was fitted on, insert raw `sensor_10` at channel 10, omit `sensor_20`, and preserve the remaining channel order. Re-evaluate into a new, separate report directory; retain the existing predictions and metrics as historical outputs.

For a future canonical pipeline, replace the hard-coded sequence feature list with a single saved feature-order source and regenerate FD001 sequences before retraining. Do not silently apply the preprocessor feature order to existing checkpoints: that would change their training-time input semantics. No corrective code or artifact changes were made in this audit.

## Safety verification

Before the audit, SHA-256 hashes were recorded for all 273 existing files under `data/`, `models/`, `experiments/`, `reports/`, `logs/`, and `src/`. The only file created by this task is this new report. A post-report hash check confirmed every pre-existing file, including checkpoints, predictions, metrics, preprocessing artifacts, explainability outputs, and FD002 artifacts, is unchanged.
