# Backend API documentation

Base URL: `http://127.0.0.1:8000`. Interactive OpenAPI/Swagger: `http://127.0.0.1:8000/docs`.

## Input contract

Prediction, comparison, uncertainty, explanation, and sensor-analysis JSON requests accept either `sequence` or `csv_text`, exactly one per request. A sequence is a list of named raw-value objects; every object must include a positive integer `cycle`, the same exact feature keys, and finite numeric values. Cycles must be strictly increasing. Features are never interpreted by input position.

- FD001 has 18 model channels in this exact order: `setting_1, setting_2, setting_3, sensor_2, sensor_3, sensor_4, sensor_6, sensor_7, sensor_8, sensor_9, sensor_10, sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_21`. Raw requests must additionally include `sensor_20`, because the saved scaler was fitted with it. Its transformed channel is not passed to the models. `sensor_10` is passed raw by name because it is not a scaler fit feature.
- FD002 accepts `setting_1, setting_2, setting_3`, then `sensor_1` through `sensor_21` (24 total). The saved setting scaler, regime model, and regime-specific sensor scalers are applied.
- Inputs with 1–29 rows are left-padded by repeating the first row. Inputs over 30 rows retain only the final 30. CSV rows must already be in strictly increasing cycle order; a single engine is accepted. CSV may include one `engine_id` column, which must identify one positive integer engine.
- CSV accepts at most 10,000 data rows; larger CSV inputs return HTTP 413 before preprocessing. No scaler is fitted or updated. CSV is parsed in memory and is not written to disk.

## Endpoints

| Method and path | Purpose / response |
|---|---|
| `GET /` | Backend identity and docs link. |
| `GET /health` | Process liveness. |
| `GET /api/system/status` | Loaded model count, preprocessors, frozen calibration hash, and unavailable-component error codes. |
| `GET /api/models` | All loaded models with checkpoint hash, config, input dimension, and sequence length. Checkpoint paths are not returned. |
| `GET /api/models/{dataset}` | Dataset-specific model availability; dataset is FD001 or FD002. |
| `POST /api/predict` | One deterministic checkpoint prediction, `prediction_id`, dataset/model, RUL, and preprocessing metadata. |
| `POST /api/predict/csv` | Same prediction response using multipart fields `dataset`, `model`, and UTF-8 CSV `file`. |
| `POST /api/compare` | Runs all available dataset models on the same processed sequence and returns one prediction/history ID per model. |
| `POST /api/uncertainty` | Returns mean prediction, spread/scale, variance/scale-squared, raw reference bands, frozen calibrated 50/80/90% intervals, method, and calibration hash. |
| `POST /api/explain` | Returns model prediction, method, baseline, feature attribution and (for neural models) time attribution. Contributions are not causal evidence. |
| `GET /api/history?limit=100&offset=0` | Newest-first local history, paginated. |
| `GET /api/history/{prediction_id}` | One metadata-only history record. |
| `DELETE /api/history/{prediction_id}` | Deletes one record. |
| `POST /api/sensor-analysis` | Mean, population standard deviation, min/max, latest value, and recent raw change per submitted feature. Descriptive only. |
| `POST /api/maintenance-status` | Classifies a supplied prediction using configurable urgent/warning thresholds; response says thresholds are not validated industrial limits. |

Model names: FD001 `LSTM`, `XGBoost`, `TCN baseline`, `TCN selected`; FD002 `LSTM`, `XGBoost`, `TCN`. TCN aliases are accepted as shown by `/api/models`.

## Response fields

- `/` returns `service`, `status`, and `docs`; `/health` returns `status` and `service`. `/api/system/status` returns loaded-model count, model records, preprocessor readiness, frozen calibration availability/hash, and per-component error codes. It does not return the project root or exception messages.
- Model records contain dataset, model label, availability, checkpoint SHA-256, model input feature count, window length, model kind, and saved configuration. Filesystem paths and raw load errors are omitted from public responses.
- `/api/predict` and `/api/predict/csv` return `prediction_id`, `dataset`, `model`, finite `predicted_rul`, and `metadata` (input row count, padding/truncation, exact model channel order, preprocessing statement, and input format).
- `/api/compare` returns `predictions[]` entries with prediction ID, model, and RUL, plus shared input metadata and `comparable_input`.
- `/api/uncertainty` returns the same prediction identity plus `uncertainty`: mean prediction, standard deviation or local scale, variance or scale squared, raw reference intervals, calibrated intervals keyed `50`, `80`, `90`, pass count for neural models, method, calibration source/hash, and guarantee limitation.
- `/api/explain` returns dataset/model, prediction, method, baseline prediction, signed-contribution interpretation, `causal_claim=false`, and `feature_importance[]`; neural responses include per-time importance/attribution shape, XGBoost includes temporal contributions, base value, and additivity check.
- History returns `items[]` or one record containing UUID, UTC timestamp, dataset, model, predicted RUL, optional uncertainty, and metadata. It does not return raw sensor rows.
- Sensor analysis returns validated row count and `features[]` with raw mean, population standard deviation, min, max, latest value, and five-sample recent change.
- Maintenance status returns `urgent`, `warning`, or `normal`, the applied thresholds, `thresholds_are_scientifically_validated=false`, and an explanatory note.

## Example JSON body

```json
{
  "dataset": "FD002",
  "model": "LSTM",
  "sequence": [
    {"cycle": 1, "setting_1": 0.0, "setting_2": 0.0, "setting_3": 100.0, "sensor_1": 0.0, "sensor_2": 0.0, "sensor_3": 0.0, "sensor_4": 0.0, "sensor_5": 0.0, "sensor_6": 0.0, "sensor_7": 0.0, "sensor_8": 0.0, "sensor_9": 0.0, "sensor_10": 0.0, "sensor_11": 0.0, "sensor_12": 0.0, "sensor_13": 0.0, "sensor_14": 0.0, "sensor_15": 0.0, "sensor_16": 0.0, "sensor_17": 0.0, "sensor_18": 0.0, "sensor_19": 0.0, "sensor_20": 0.0, "sensor_21": 0.0}
  ]
}
```

The numbers above only illustrate request shape; they are not representative engine values or model results.

## Errors and CORS

Errors use `{ "error": { "code": "...", "message": "...", "details": ... } }`. Common statuses: 413 for request bodies over 1,100,000 bytes, CSV uploads over 1,000,000 bytes, or CSVs over 10,000 rows; 422 for invalid schema/features/cycles/model name; 404 for unknown dataset/history ID; and 503 for unavailable checkpoint/preprocessor/calibration. CORS permits only `FRONTEND_ORIGIN`, default `http://localhost:5173`; set it to the actual React dev origin before startup. CORS is not authentication or authorization.
