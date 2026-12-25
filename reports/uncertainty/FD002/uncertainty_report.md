# FD002 uncertainty estimation

MC Dropout uses the saved LSTM/TCN checkpoint with only explicit Dropout modules in training mode. Parameters remain fixed; BatchNorm is absent. The one-layer LSTM has no recurrent-stack dropout, so stochasticity comes from its Dropout head. Fifty stochastic forward passes use a fixed per-pass seed sequence.

Neural intervals use validation-calibrated normalized split-conformal factors applied to MC predictive standard deviation. XGBoost uses a 30-neighbor validation residual RMS scale, then validation-calibrated normalized residual quantiles. The XGBoost local-scale assumption is not a probabilistic guarantee. Validation labels use capped training targets; official test RUL is uncapped.

Raw MC percentile bands are diagnostic intervals. XGBoost reference bands use Gaussian quantile multipliers on its local residual scale and are not probabilistic guarantees. Calibrated intervals are the validation-frozen intervals evaluated below. Neither interval family is a conditional guarantee; exchangeability and validation-to-test similarity are assumptions.

## LSTM

Checkpoint: `models/FD002/lstm/best.pt` (SHA-256 `81f27527d9de875385ca2ade6a1c220b2ac67f0a2ac9039bb95d0d25ff42bd3b`).

Validation-calibrated interval metrics:

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.500 | 16.270 | 35.263 |
| 80% | 0.800 | 34.208 | 54.355 |
| 90% | 0.900 | 48.961 | 68.595 |

Held-out official-test metrics (labels accessed after frozen calibration):

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.328 | 14.519 | 63.791 |
| 80% | 0.579 | 30.525 | 108.194 |
| 90% | 0.734 | 43.689 | 147.678 |

Coverage degradation (test minus validation): `{"50": -0.17186323908033474, "80": -0.2209465553807468, "90": -0.16655496820625526}`.
Test Spearman uncertainty/error correlation: 0.5844945124014892; error-detection AUROC: 0.8066346035269454.

## TCN

Checkpoint: `models/FD002/tcn/best.pt` (SHA-256 `a7838f0c1240feda18ffbcc2314aaa6492449a2ec8ad6c8eed1224f88a5d3dd0`).

Validation-calibrated interval metrics:

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.500 | 21.672 | 40.913 |
| 80% | 0.800 | 39.580 | 57.036 |
| 90% | 0.900 | 51.866 | 68.609 |

Held-out official-test metrics (labels accessed after frozen calibration):

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.490 | 21.368 | 65.755 |
| 80% | 0.683 | 39.025 | 114.382 |
| 90% | 0.764 | 51.139 | 168.223 |

Coverage degradation (test minus validation): `{"50": -0.009701076918172569, "80": -0.11669945113364255, "90": -0.13566693731822432}`.
Test Spearman uncertainty/error correlation: 0.33183981323516204; error-detection AUROC: 0.6225509533201841.

## XGBoost

Checkpoint: `models/FD002/xgboost/best.json` (SHA-256 `1799a1869eaea0b21c1dc1014fe72ad8f5b995b7c43c7f9c9503a7016cbe52d0`).

Validation-calibrated interval metrics:

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.500 | 18.043 | 33.569 |
| 80% | 0.800 | 30.704 | 47.205 |
| 90% | 0.900 | 42.361 | 57.925 |

Held-out official-test metrics (labels accessed after frozen calibration):

| Nominal | Coverage | Mean width | Mean interval score |
|---:|---:|---:|---:|
| 50% | 0.425 | 18.700 | 60.851 |
| 80% | 0.610 | 31.822 | 108.217 |
| 90% | 0.730 | 43.903 | 157.874 |

Coverage degradation (test minus validation): `{"50": -0.07533814255523824, "80": -0.19005852449271587, "90": -0.1704159720672591}`.
Test Spearman uncertainty/error correlation: 0.36511577751010427; error-detection AUROC: 0.6634847906325569.

## Limitations

Calibration uses the single saved validation split, and test targets are not used to adjust interval factors. The test set has only 100 FD001 or 259 FD002 engines. Capped validation targets versus uncapped test labels may reduce coverage for high-RUL engines. MC Dropout is an approximate model uncertainty method, not a full posterior. The XGBoost local residual method relies on local residual comparability. Risk-coverage and error-detection results are cohort diagnostics.
