# FD001/FD002 uncertainty comparison

Calibration factors were fitted on each dataset's validation split and frozen before official-test labels were opened. Test results below are held-out evaluation only.

| Dataset | Model | Nominal | Test coverage | Mean width | Interval score | Test−validation coverage |
|---|---|---:|---:|---:|---:|---:|
| FD001 | LSTM | 50% | 0.300 | 11.653 | 39.910 | -0.200 |
| FD001 | LSTM | 80% | 0.650 | 29.255 | 56.121 | -0.150 |
| FD001 | LSTM | 90% | 0.840 | 42.035 | 62.755 | -0.060 |
| FD001 | TCN baseline | 50% | 0.360 | 13.776 | 46.760 | -0.140 |
| FD001 | TCN baseline | 80% | 0.660 | 33.896 | 66.460 | -0.140 |
| FD001 | TCN baseline | 90% | 0.850 | 49.525 | 79.705 | -0.050 |
| FD001 | TCN selected | 50% | 0.370 | 14.314 | 40.271 | -0.130 |
| FD001 | TCN selected | 80% | 0.750 | 32.718 | 57.003 | -0.050 |
| FD001 | TCN selected | 90% | 0.860 | 45.210 | 68.677 | -0.040 |
| FD001 | XGBoost | 50% | 0.460 | 17.463 | 35.024 | -0.040 |
| FD001 | XGBoost | 80% | 0.680 | 27.565 | 52.163 | -0.120 |
| FD001 | XGBoost | 90% | 0.800 | 37.024 | 66.642 | -0.100 |
| FD002 | LSTM | 50% | 0.328 | 14.519 | 63.791 | -0.172 |
| FD002 | LSTM | 80% | 0.579 | 30.525 | 108.194 | -0.221 |
| FD002 | LSTM | 90% | 0.734 | 43.689 | 147.678 | -0.167 |
| FD002 | TCN | 50% | 0.490 | 21.368 | 65.755 | -0.010 |
| FD002 | TCN | 80% | 0.683 | 39.025 | 114.382 | -0.117 |
| FD002 | TCN | 90% | 0.764 | 51.139 | 168.223 | -0.136 |
| FD002 | XGBoost | 50% | 0.425 | 18.700 | 60.851 | -0.075 |
| FD002 | XGBoost | 80% | 0.610 | 31.822 | 108.217 | -0.190 |
| FD002 | XGBoost | 90% | 0.730 | 43.903 | 157.874 | -0.170 |

## Method and interpretation

Neural uncertainty is MC Dropout standard deviation. XGBoost uncertainty is a local validation residual RMS scale. Coverage and error-ranking statistics describe these held-out cohorts; they do not establish conditional coverage or a probabilistic guarantee. No official test label was used for calibration or method selection.

## Exact commands

```powershell
.\.venv\Scripts\python.exe -m src.training.estimate_uncertainty --phase calibrate
.\.venv\Scripts\python.exe -m src.training.estimate_uncertainty --phase test
```

Frozen calibration SHA-256: `8413fef8bc8dfb1e0f30a68b9c62b4ae5e19cf9d4873a3a58c8503d0a39dc38e`.
