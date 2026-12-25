# Backend audit report

## Scope and initial findings

At the start of this work, `backend/`, `frontend/`, and `tests/` had no implementation files. There was no FastAPI application, registered router, API schema, CORS policy, history store, or existing test suite. Existing project scripts and research artifacts were present, but none was connected to HTTP routes.

| Component before implementation | Classification | Evidence |
|---|---|---|
| FastAPI application/routing | Missing | No `backend` Python modules or FastAPI app existed. |
| Checkpoint loading | Partially implemented | Training/evaluation scripts loaded checkpoints independently; no shared process registry. |
| FD001 preprocessing | Complete offline; missing in API | Corrected helper verifies 18-channel order and saved scaler order. |
| FD002 preprocessing | Complete offline; missing in API | Saved regime model, setting scaler, and regime sensor scalers available. |
| Input validation | Missing | No API request schemas or CSV endpoint. |
| LSTM/TCN/XGBoost inference | Complete offline; missing in API | Existing model classes/checkpoints, no HTTP integration. |
| Explainability | Complete offline; missing in API | Verified TreeSHAP/IG helpers and v2 artifacts, no input-specific endpoint. |
| Uncertainty | Complete offline; missing in API | Frozen validation calibration and 50-pass MC Dropout exist, no route. |
| Prediction history | Missing | No persistence layer. |
| Error handling/logging | Missing | No centralized HTTP error envelope or request service logging. |
| CORS | Missing | No frontend origin configuration. |
| API response schemas | Missing | No Pydantic API contracts. |
| Tests | Missing | `tests/` had no test files. |
| Frontend integration target | Requires verification | `frontend/` is empty, so its actual development origin and client behavior cannot be inspected. |

## Implemented state

The new API loads seven model checkpoints once per application process and reports missing/unloadable models as unavailable. It uses named raw features, the saved scaler and FD002 operating-regime transform, and a 30-cycle final window with left padding for short inputs. No preprocessing fit occurs during requests.

FD001's model channels follow `src.data.generate_sequences.FEATURES`. The request uses named raw values for those 18 channels and also requires `sensor_20`, because it belongs to the scaler's fitted input even though it is not a model channel. The scaler receives its original fitted order; the 18 model channels are then assembled by name.

FD002 uses the saved 24-feature list and saved operating-regime model and scalers. Validation targets are used only to build the existing XGBoost residual-scale reference for uncertainty. Official test labels are not used by API startup or request inference.

Neural uncertainty uses the frozen 50-pass MC Dropout setup. XGBoost uses a K=30 nearest-validation-prediction residual RMS scale and the frozen validation factors; the local-scale assumption is documented and is not described as a probabilistic guarantee. TreeSHAP and Integrated Gradients are computed for the submitted sequence. History persists only a prediction, dataset/model, timestamp, uncertainty summary, and non-sensitive input metadata, not raw sensor rows.

## Remaining verification limits

- No frontend source exists, so actual React integration cannot be exercised. CORS defaults to `http://localhost:5173` and is configurable with `FRONTEND_ORIGIN`.
- The API accepts one engine per request. Multi-engine CSV files are rejected.
- Maintenance thresholds default to 30/60 RUL cycles for convenient local use, but are configurable and explicitly marked unvalidated.
- There is no authentication; bind to localhost for local development unless an access-control layer is added.
- Coverage calibrated on the validation split degrades on held-out test data. The API returns frozen intervals without adapting them to user data.

## Protected artifact verification

Before/after SHA-256 comparison covered 357 existing files under `data/`, `models/`, `experiments/`, `reports/`, and `logs/`. All 357 hashes matched. Per-file before/after values are recorded in `protected_artifact_hashes.json`.
