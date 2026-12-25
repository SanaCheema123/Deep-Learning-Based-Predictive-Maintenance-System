# Backend test report

Command: `.\.venv\Scripts\python.exe -m pytest -q tests`

Result: **18 passed, 0 failed**. Tests exercise FastAPI lifespan startup, health/status/OpenAPI, FD001 and FD002 model availability, 7 checkpoint predictions, comparison, uncertainty for all 7 models, explainability for all 7, history create/list/reopen/delete, sensor analytics, configurable maintenance status, invalid feature/cycle/type/CSV cases, CSV upload, CORS, error envelopes, and unavailable-checkpoint behavior.

Synthetic finite sensor rows are used for request-path tests; their predictions are only smoke-test outputs and are not reported as model evaluation results. Existing project `tests/` contained no tests before this work, so there were no pre-existing tests to regress against.

Warnings: (1) `torch.nn.utils.weight_norm` deprecation warning from the existing TCN model; (2) Starlette warns that the installed HTTPX integration will eventually prefer `httpx2`. Neither caused a failure.

Real-process startup was also checked with Uvicorn on `127.0.0.1:8000`; `/health` and `/docs` responded successfully.
