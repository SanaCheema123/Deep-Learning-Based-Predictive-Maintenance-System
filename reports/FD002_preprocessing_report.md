# FD002 preprocessing and sequence preparation report

## Scope and safety

FD002 preprocessing and sequence generation completed without training any model. The scripts write only under `data/processed/FD002/`. They do not open or load the official `RUL_FD002.txt` values. A verification step counted its non-empty lines only to check that the label count equals the sorted test engine count; no label values were read or used. Existing FD001 files under processed data, models, reports, and experiments were SHA-256 checked before and after this work: all 102 previously existing files were unchanged.

## Read-only source audit

The existing FD001 preprocessor constructs RUL as per-engine maximum cycle minus current cycle, caps target values at 125, makes an engine-wise 80/20 split with `random_state=42`, and fits a global `StandardScaler` on training rows only. It detects constant sensors on FD001 training data and retains all three settings. The FD001 sequence generator sorts by engine and cycle, emits a cycle-ending sliding window per row, and left-pads short windows by repeating the first row. Its feature list is hard-coded to FD001's feature exclusions, so it was not reused for FD002. FD002 constant features were detected from the FD002 training partition instead.

## Dataset statistics

| Split | Engines | Rows | Cycles per engine | Missing cells |
|---|---:|---:|---:|---:|
| FD002 train raw | 260 | 53,759 | 128–378 | 0 |
| FD002 test raw | 259 | 33,991 | 21–367 | 0 |

Each row has three operating settings and 21 sensor columns. In raw FD002 training data, the settings have 536, 105, and 2 distinct values respectively. There are 9,824 distinct joint setting rows. No sensor or setting column is globally constant in the training data. Training-derived uncapped RUL ranges from 0 to 377 cycles.

The dataset README identifies FD002 as having six operating conditions. The condition labels are not supplied per row, so this preparation uses unsupervised KMeans on the three operating settings to assign six regimes. These are inferred regimes, not ground-truth operating-condition labels.

## Preprocessing decisions

- The train/validation split is by engine, with seed 42 and 20% of training engines assigned to validation: 208 train engines and 52 validation engines. The sets are disjoint.
- For each complete training engine, RUL is `that engine's max cycle - current cycle`. The training and validation targets are capped at 125 by default. `--rul-cap` can change the cap.
- The split is made before feature-constant detection and all scaler/cluster fitting. Constant sensor detection found no constant sensors in the 208-engine training partition. All 21 sensors and all 3 settings are retained, in the saved order `setting_1`, `setting_2`, `setting_3`, then `sensor_1` through `sensor_21` (24 features).
- The settings `StandardScaler` is fitted on training partition rows only. KMeans with six clusters, seed 42 and `n_init=10` is fitted to those scaled settings only. Six sensor `StandardScaler` instances are fitted separately, one per inferred regime, using only training partition rows assigned to each regime. Validation and test inputs reuse these fitted objects; no validation/test statistics are fit.
- Training regimes had these row counts: 10,857; 6,572; 6,450; 6,535; 6,507; and 6,543. Cluster IDs are model-generated labels and do not imply an ordering of operating severity.

This regime-aware normalization is the explicit FD002 handling choice because the source describes six operating conditions and the FD001 global-scaling setup does not account for them. The mapping is based only on settings and training rows. It is a reproducible preprocessing choice, not a claim that six-cluster KMeans is uniquely optimal.

## Sequence artifacts

Window length is 30 cycles and feature count is 24. One training/validation sequence is emitted for every cycle-ending row, grouped within a single engine. The six test engines with fewer than 30 observations are left-padded by repeating their first observed row, matching the FD001 sequence convention.

| Array | Shape |
|---|---|
| `X_train.npy` | `(43464, 30, 24)` |
| `y_train.npy` | `(43464,)` |
| `X_validation.npy` | `(10295, 30, 24)` |
| `y_validation.npy` | `(10295,)` |
| `X_test.npy` | `(259, 30, 24)` |
| `test_engine_ids.npy` | `(259,)` |

The sequence metadata also records train/validation sequence engine IDs in `train_engine_ids.npy` and `validation_engine_ids.npy` for engine-boundary auditing. Test sequences contain inputs only; test RUL labels are intentionally absent.

## Verification

- All arrays are finite and have the expected shapes; each feature window is exactly `(30, 24)`.
- Train and validation sequence counts equal their processed row counts. Their engine IDs match their source rows, and train/validation engine sets do not overlap.
- Saved feature order matches the preprocessor, processed tables, and sequence metadata.
- RUL arrays match their processed, training-derived capped targets; target maxima are at most 125.
- Settings scaler sample count and means match only the training partition. Each regime sensor scaler sample count and means match only training rows assigned to its regime.
- There are 259 sorted test engine IDs, matching the 259 non-empty lines in the official RUL file. The label values themselves were not read. The sequences therefore use sorted engine-ID order; the standard C-MAPSS convention that RUL rows correspond to test engines in that same order remains an assumption until later evaluation explicitly reads and checks label values.
- On a deterministic rerun with the same arguments, CSV, JSON, and NumPy output files were byte-identical. The `.joblib` file bytes were not identical, but its feature order, scaler means/scales, regime counts, and model state were numerically reproducible; KMeans center maximum absolute difference was `2.22e-16` due to floating-point behavior.
- SHA-256 checks confirmed all 102 pre-existing protected FD001 files were unchanged.

## Limitations and unresolved points

The inferred six regimes are not externally labeled ground truth. The standard sorted-engine-to-RUL-row correspondence has not been verified against label values, by design. Six short test engines use first-row left-padding to reach 30 cycles; this affects their synthetic leading positions and should be noted when their later predictions are interpreted. The scaler setup is fixed and reproducible but has not been evaluated against alternative regime normalization methods. No model training or official-test evaluation was performed.

## Files created

- `src/data/preprocess_fd002.py`
- `src/data/generate_fd002_sequences.py`
- `data/processed/FD002/train_FD002_processed.csv`
- `data/processed/FD002/validation_FD002_processed.csv`
- `data/processed/FD002/fd002_preprocessor.joblib`
- `data/processed/FD002/fd002_feature_order.json`
- `data/processed/FD002/fd002_split_metadata.json`
- `data/processed/FD002/sequences/X_train.npy`
- `data/processed/FD002/sequences/y_train.npy`
- `data/processed/FD002/sequences/train_engine_ids.npy`
- `data/processed/FD002/sequences/X_validation.npy`
- `data/processed/FD002/sequences/y_validation.npy`
- `data/processed/FD002/sequences/validation_engine_ids.npy`
- `data/processed/FD002/sequences/X_test.npy`
- `data/processed/FD002/sequences/test_engine_ids.npy`
- `data/processed/FD002/sequences/fd002_sequence_metadata.json`
- `reports/FD002_preprocessing_report.md`

## Reproduction commands

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m src.data.preprocess_fd002 --rul-cap 125 --seed 42 --validation-fraction 0.20 --regimes 6
.\.venv\Scripts\python.exe -m src.data.generate_fd002_sequences --window 30
```
