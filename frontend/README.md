# Predictive Maintenance Frontend

React and TypeScript dashboard for the FastAPI NASA C-MAPSS predictive maintenance API.

## Start

From the project root, start the backend:

```powershell
$env:FRONTEND_ORIGIN = "http://localhost:5173"
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

In another PowerShell window:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend uses `http://127.0.0.1:8000` by default; set `VITE_API_URL` before starting Vite to change the API base URL.

## Checks

```powershell
npm run typecheck
npm test
npm run build
```

CSV input must contain one engine, strictly increasing integer `cycle`, and the exact raw feature columns required by FD001 or FD002. FD001 accepts its model channels plus `sensor_20`; FD002 accepts `setting_1` through `setting_3` and `sensor_1` through `sensor_21`. An optional single `engine_id` column is allowed. Uploads are limited to 1,000,000 bytes and 10,000 data rows.

See [`../reports/frontend/frontend_completion_report.md`](../reports/frontend/frontend_completion_report.md) and [`../reports/frontend/frontend_test_report.md`](../reports/frontend/frontend_test_report.md) for implementation and verification details.
