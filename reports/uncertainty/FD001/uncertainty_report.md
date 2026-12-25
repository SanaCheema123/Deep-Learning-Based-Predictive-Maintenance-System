# FD001 uncertainty estimation

MC Dropout uses the saved LSTM/TCN checkpoint with only explicit Dropout modules in training mode. Parameters remain fixed; BatchNorm is absent. The one-layer LSTM has no recurrent-stack dropout, so stochasticity comes from its Dropout head. Fifty stochastic forward passes use a fixed per-pass seed sequence.

Neural intervals use validation-calibrated normalized split-conformal factors applied to MC predictive standard deviation. XGBoost uses a 30-neighbor validation residual RMS scale, then validation-calibrated normalized residual quantiles. The XGBoost local-scale assumption is not a probabilistic guarantee. Validation labels use capped training targets; official test RUL is uncapped.

Raw MC percentile bands are diagnostic intervals. XGBoost reference bands use Gaussian quantile multipliers on its local residual scale and are not probabilistic guarantees. Calibrated intervals are the validation-frozen intervals evaluated below. Neither interval family is a conditional guarantee; exchangeability and validation-to-test similarity are assumptions.

## LSTM

Checkpoint: `models/lstm_fd001_best.pt` (SHA-256 `fc5289ec7a7e8318bc8f3f31e72bb1351da76df6a08cadafbccf5f96e85e46cb`).

Validation-calibrated interval metrics:

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.500 | 12.706 | 31.865 |
| 80% | 0.800 | 31.899 | 50.509 |
| 90% | 0.900 | 45.835 | 63.453 |

Held-out official-test metrics (labels accessed after frozen calibration):

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.300 | 11.653 | 39.910 |
| 80% | 0.650 | 29.255 | 56.121 |
| 90% | 0.840 | 42.035 | 62.755 |

Coverage degradation (test minus validation): `{"50": -0.20024570024570026, "80": -0.15024570024570028, "90": -0.06024570024570031}`.
Test Spearman uncertainty/error correlation: 0.3053705370537053; error-detection AUROC: 0.6608333333333333.

## TCN baseline

Checkpoint: `models/tcn_fd001_best.pt` (SHA-256 `ddbb6e46f977ddf10617226c7272bb27cb3dd5d89b1aec5e777e08feb46d074b`).

Validation-calibrated interval metrics:

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.500 | 14.395 | 36.185 |
| 80% | 0.800 | 35.418 | 56.064 |
| 90% | 0.900 | 51.749 | 69.446 |

Held-out official-test metrics (labels accessed after frozen calibration):

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.360 | 13.776 | 46.760 |
| 80% | 0.660 | 33.896 | 66.460 |
| 90% | 0.850 | 49.525 | 79.705 |

Coverage degradation (test minus validation): `{"50": -0.14024570024570027, "80": -0.14024570024570027, "90": -0.0502457002457003}`.
Test Spearman uncertainty/error correlation: 0.33665766576657663; error-detection AUROC: 0.6506568144499179.

## TCN selected

Checkpoint: `experiments/tcn/tcn_h32_d0.1_lr0.001_b64_cap125_s42/best.pt` (SHA-256 `cf39a8c6bdd2a16bc3fad03638f81ce998661455a11bae2454c7764da2574a05`).

Validation-calibrated interval metrics:

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.500 | 14.931 | 33.130 |
| 80% | 0.800 | 34.129 | 49.325 |
| 90% | 0.900 | 47.160 | 58.971 |

Held-out official-test metrics (labels accessed after frozen calibration):

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.370 | 14.314 | 40.271 |
| 80% | 0.750 | 32.718 | 57.003 |
| 90% | 0.860 | 45.210 | 68.677 |

Coverage degradation (test minus validation): `{"50": -0.13024570024570026, "80": -0.0502457002457003, "90": -0.04024570024570029}`.
Test Spearman uncertainty/error correlation: 0.43455145514551446; error-detection AUROC: 0.7037351443123939.

## XGBoost

Checkpoint: `models/xgboost_fd001.json` (SHA-256 `3151d3ae8d5a0ec6c992800fa27dc3d2e66ea4af8d356eac219e61ca1df0f1c6`).

Validation-calibrated interval metrics:

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.500 | 15.351 | 26.514 |
| 80% | 0.800 | 24.231 | 36.861 |
| 90% | 0.900 | 32.546 | 44.764 |

Held-out official-test metrics (labels accessed after frozen calibration):

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.460 | 17.463 | 35.024 |
| 80% | 0.680 | 27.565 | 52.163 |
| 90% | 0.800 | 37.024 | 66.642 |

Coverage degradation (test minus validation): `{"50": -0.04024570024570023, "80": -0.12024570024570025, "90": -0.10024570024570023}`.
Test Spearman uncertainty/error correlation: 0.4156448114174466; error-detection AUROC: 0.7926570458404075.

## Limitations

Calibration uses the single saved validation split, and test targets are not used to adjust interval factors. The test set has only 100 FD001 or 259 FD002 engines. Capped validation targets versus uncapped test labels may reduce coverage for high-RUL engines. MC Dropout is an approximate model uncertainty method, not a full posterior. The XGBoost local residual method relies on local residual comparability. Risk-coverage and error-detection results are cohort diagnostics.
