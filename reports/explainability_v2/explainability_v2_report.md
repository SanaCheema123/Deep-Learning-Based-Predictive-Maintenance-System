# Explainability v2 final report

Generated FD001 and FD002 explanations without training, changing model inputs, or reading official-test RUL labels.

FD001 validation and corrected official-test explanations cover LSTM, XGBoost, baseline TCN, and selected TCN. FD002 official-test explanations cover LSTM, XGBoost, and TCN. Existing FD002 validation explanations were mapping-audited and not regenerated.

XGBoost uses native exact TreeSHAP over latest, mean, standard deviation, minimum, maximum, and slope temporal features. Neural models use Integrated Gradients with the per-time-position median training sequence as reference and 16 trapezoidal steps. Contributions are relative to each method reference and are not causal evidence.

Official-test examples were selected by the 10th, 50th, and 90th percentiles of ensemble mean predicted RUL. Actual test labels were not loaded or used. Global official-test attributions use deterministic input-only samples.

FD001 validation uses the verified generator channel order; FD001 official-test explanations use the corrected saved test sequences. FD002 mapping is consistent. Cross-dataset sensor shares are normalized within each model; raw SHAP and IG magnitudes are not directly compared.

Verification: 11 explanation runs; finite attributions=True; prediction preservation=True; checkpoints unchanged=True; test labels used=False.

## Limitations

FD001 sensor_10 is constant in training and occurs as an unscaled raw model channel; sensor_20 was scaler-fitted but is omitted from model inputs. Integrated Gradients depends on a training-median reference. TreeSHAP groups temporal statistics, and original-sensor aggregation sums their mean absolute contributions. Comparisons reflect model behavior, not causation.

## Created files

The complete file inventory is in [`created_files.txt`](created_files.txt) (including this generator). It lists all generated PNG, CSV, JSON, and Markdown artifacts.

## Exact command

```powershell
.\.venv\Scripts\python.exe -m src.explainability.generate_explanations_v2
```
