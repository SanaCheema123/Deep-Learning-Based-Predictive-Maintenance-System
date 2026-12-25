# Cross-dataset and cross-model explainability comparison

The comparison uses validation inputs only. XGBoost rows aggregate temporal TreeSHAP statistics back to each original feature; LSTM/TCN rows aggregate absolute Integrated Gradients across time. Shares normalize within each model to 100%, since the methods and units differ.

FD001 includes both the baseline TCN and validation-selected TCN. FD002 includes its trained TCN. Case explanations are available in each dataset/model folder; individual contributions can differ from global rankings.

Do not interpret feature attribution as causal effect. FD001 also has a verified feature-order discrepancy between preprocessor metadata and the sequence generator; reports use the actual sequence generator input mapping. See the FD001 report.
