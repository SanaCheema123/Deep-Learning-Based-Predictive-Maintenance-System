# Frontend test report

## Environment and outcome

- Dependencies installed successfully with `npm install --no-audit --no-fund`.
- TypeScript check: **passed** with `npm run typecheck`.
- Frontend test suite: **passed**, 1 file and 4 tests with `npm test`.
- Production build: **passed** with `npm run build` (Vite 6.4.6; 2,059 modules transformed). Vite emitted a non-blocking notice that the minified JS bundle exceeds 500 kB.
- Started Vite and confirmed all seven route URLs return the SPA entry point with HTTP 200.
- Backend health, status, model list, history list/detail/delete, CSV prediction, compare, uncertainty, explain, and sensor-analysis endpoints were exercised successfully against the live local service. The inference input came from 30 actual rows in `data/raw/train_FD001.txt`; it was sent in memory and no research data file was changed.
- Backend offline behavior was checked before startup: the frontend API host was unreachable. The client reports a friendly backend-offline message for this condition.
- Responsive breakpoints were implemented in CSS; viewport rendering was not automated in a browser.

## API contract checks performed

- Verified multipart field names for `/api/predict/csv` against the route implementation.
- Verified JSON `csv_text` request shape and response contracts against route implementations and Pydantic schemas.
- Aligned uncertainty interval bounds, feature attribution fields, and raw sensor statistics with `backend/services/pipeline.py`.
- UI error handling avoids exposing stack traces, debug details, or internal paths.

## Next verification commands

From `frontend/`:

```powershell
npm install
npm run typecheck
npm test
npm run build
```

Start both local services using the commands in `frontend_completion_report.md` when running the app again.
