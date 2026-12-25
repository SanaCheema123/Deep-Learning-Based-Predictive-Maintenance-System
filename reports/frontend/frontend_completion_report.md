# Frontend completion report

## Implemented

- React, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React, React Router, and Axios frontend under `frontend/`.
- Responsive application shell and seven routes: Dashboard, RUL Prediction, Model Comparison, Uncertainty Analysis, Explainable AI, Sensor Analytics, and Prediction History.
- Central API client with request timeout and user-safe error messages; typed endpoint response contracts.
- Dynamic backend health, system, model, and history reads. Dataset-specific model choices come from the model API.
- CSV browser validation for required named columns, finite values, increasing cycle order, and optional positive `engine_id` before submission.
- Live prediction upload, model comparison, uncertainty, explainability, sensor statistics, and history detail/delete workflows.
- Prediction history records and analytics are rendered only from backend responses. No synthetic model results or dashboard metrics are included.

## Integrated API endpoints

`GET /health`, `GET /api/system/status`, `GET /api/models`, `GET /api/history`, `GET /api/history/{prediction_id}`, `DELETE /api/history/{prediction_id}`, `POST /api/predict/csv`, `POST /api/compare`, `POST /api/uncertainty`, `POST /api/explain`, and `POST /api/sensor-analysis`.

## Verification status

- Backend contract source inspected: `reports/backend/backend_api_documentation.md`, route implementations, and Pydantic schemas.
- Live backend verification: **passed**. Started the existing FastAPI app on CPU; health returned `200`, system status reported all 7 configured models and calibration available, and the model list returned the FD001 and FD002 entries.
- Ran real API inference using a 30-cycle engine sequence selected from the repository's NASA FD001 training dataset: CSV prediction, compare, uncertainty, explainability, and sensor analysis returned `200`. Retrieved and then deleted the created history record successfully.
- Frontend typecheck and unit tests passed; production build passed. See `frontend_test_report.md` for commands and build output.
- CORS origin for the Vite app is `http://localhost:5173`, matching the backend default.

## Run commands (PowerShell, project root)

```powershell
$env:FRONTEND_ORIGIN = "http://localhost:5173"
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window:

```powershell
Set-Location frontend
npm install
npm run dev
```

The UI is served at `http://localhost:5173` and uses `http://127.0.0.1:8000` by default. Set `VITE_API_URL` before `npm run dev` to use another API base URL.

## Limitations

- The history page currently loads the first 100 records; the API supports pagination, but no next-page control is included.
- Optional maintenance threshold classification is not displayed because it was not required for the main prediction result and default thresholds are explicitly unvalidated.
