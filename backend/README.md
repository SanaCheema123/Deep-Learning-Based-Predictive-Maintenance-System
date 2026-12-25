# Predictive Maintenance API

Run from the project root in PowerShell:

```powershell
$env:FRONTEND_ORIGIN = "http://localhost:5173"
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Swagger is at `http://127.0.0.1:8000/docs`; liveness is at `http://127.0.0.1:8000/health`.
The API loads available saved checkpoints once at startup, uses CPU inference, and does not retrain. Prediction history is local SQLite metadata; raw sequences are not persisted.
See `reports/backend/backend_api_documentation.md` for request contracts and response meanings.

The documented command binds to `127.0.0.1` for local use. Network deployment requires authentication and authorization, plus an appropriate request-size limit at the deployment boundary; CORS is not access control.

Request bodies are capped at 1,100,000 bytes before FastAPI parses JSON or multipart content, including chunked requests. CSV file contents remain limited to 1,000,000 bytes and 10,000 data rows; oversized CSV content returns HTTP 413.
