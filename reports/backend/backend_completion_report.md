# Backend completion report

## Completion: 95%

Evidence: 15 HTTP operations are registered in OpenAPI, all seven existing checkpoints and both preprocessors load, FD001/FD002 feature contracts are enforced by name, saved uncertainty calibration hash is checked, inference is CPU-compatible, 18 API tests pass, and real Uvicorn startup/health/docs were verified.

## Implemented

- System, status, model availability, deterministic prediction, same-input comparison, uncertainty, input-specific explanation, metadata-only history, sensor analytics, and maintenance status routes.
- Saved FD001 corrected scaler/model mapping and saved FD002 regime preprocessing; no inference-time fit.
- Frozen validation-calibrated 50-pass neural MC Dropout and frozen XGBoost local residual-scale intervals.
- Native TreeSHAP and Integrated Gradients using existing project helpers.
- Structured Pydantic schemas, consistent HTTP error envelope, logging, SQLite history, restricted/configurable CORS, Swagger documentation, and Windows PowerShell startup instructions.

## Remaining limitations

- `frontend/` is empty. React request/response integration and the actual frontend origin remain unverified; the CORS default is `http://localhost:5173`.
- Input is one engine per request. No multi-engine bulk API or authentication is included.
- XGBoost's residual-scale uncertainty assumes local comparability of validation residuals and is not a probabilistic guarantee. Held-out coverage degradation is documented in the uncertainty report; intervals are not recalibrated on test or user inputs.
- Maintenance thresholds are configurable examples, not scientifically validated failure limits.
- No dashboard integration was performed.

## Start and check

```powershell
$env:FRONTEND_ORIGIN = "http://localhost:5173"
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Swagger: `http://127.0.0.1:8000/docs`  
Health: `http://127.0.0.1:8000/health`  
System status: `http://127.0.0.1:8000/api/system/status`

Protected artifact SHA-256 comparison is recorded in [`protected_artifact_hashes.json`](protected_artifact_hashes.json): all 357 checked files were unchanged. No existing checkpoint, prediction, metric, preprocessing, explainability, or uncertainty artifact was modified.
