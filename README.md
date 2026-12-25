# Deep Learning-Based Predictive Maintenance System


https://github.com/user-attachments/assets/83633db8-6e83-407d-8c9d-be52eabee37c


A local inference application and research codebase for estimating the remaining useful life (RUL) of simulated turbofan engines from historical sensor sequences in the NASA C-MAPSS FD001 and FD002 datasets. The project combines LSTM and temporal convolutional network (TCN) models with an XGBoost comparison model, a FastAPI service, and a React/TypeScript interface.

> **Research prototype:** RUL outputs are model estimates in cycles, not guaranteed failure dates or operational maintenance instructions. The application analyzes uploaded historical data; it does not monitor aircraft or engines live.

## Project Overview

The repository contains data preparation and training code, seven saved inference checkpoints, saved preprocessing artifacts, official test evaluation reports, uncertainty and explainability artifacts, and a browser-based application. The backend loads the available checkpoints and preprocessing artifacts at startup and performs CPU inference. It does not train models when the application starts.

The interface supports single-model prediction, same-input model comparison, uncertainty analysis, feature attribution, sensor statistics, and local prediction history. CSV uploads are processed in memory; prediction history stores metadata and results, not the raw sensor rows.

## Problem Statement

Predictive maintenance research estimates how many operating cycles remain before an asset reaches failure. The C-MAPSS benchmark provides run-to-failure turbofan simulations with multiple sensor channels. Mapping a finite sensor history to RUL is challenging because degradation patterns vary, measurements are noisy, and the official test engines stop before failure. FD002 adds operating-condition variation and is more difficult than FD001 in these experiments.

## Project Objectives

- Prepare cycle-ordered C-MAPSS sequences with reproducible, saved preprocessing.
- Train and compare recurrent, temporal convolutional, and gradient-boosted regression models.
- Evaluate models against official test labels using regression and NASA PHM metrics.
- Expose saved models through a local API and an interactive frontend.
- Provide model attribution and uncertainty information while documenting their limits.

## Key Features

- FD001 and FD002 dataset selection with dataset-specific feature contracts.
- Single-engine CSV RUL inference using saved checkpoints.
- Comparison of every available model for the selected dataset on the same sequence.
- MC Dropout uncertainty for neural models and frozen validation-calibrated uncertainty for XGBoost.
- Integrated Gradients for neural models and TreeSHAP for XGBoost.
- Descriptive sensor statistics including mean, spread, minimum, maximum, latest value, and recent change.
- SQLite-backed metadata-only prediction history with record detail and deletion.
- Request body, CSV byte, and CSV row limits.

## Technologies Used

| Area | Technologies |
|---|---|
| API | Python, FastAPI, Uvicorn, Pydantic, pandas, NumPy |
| Neural inference and training | PyTorch, LSTM, TCN |
| Classical model | XGBoost, scikit-learn |
| Saved preprocessing | joblib, scikit-learn transformers |
| Frontend | React 18, TypeScript, Vite, React Router, Axios, Recharts, Tailwind CSS |
| Local history | SQLite |
| Research artifacts | NumPy arrays, JSON metrics/configuration, PNG plots and Markdown reports |

## System Architecture

```mermaid
flowchart LR
    U[User] --> UI[React and TypeScript UI]
    UI -->|CSV or analysis request| API[FastAPI on loopback]
    API --> V[Input validation and dataset contract]
    V --> P[Saved preprocessing artifacts]
    P --> M[LSTM / TCN / XGBoost checkpoints]
    M --> R[Prediction, comparison, uncertainty, attribution]
    R --> H[(SQLite prediction metadata)]
    R --> API
    API --> UI
```

## Project Folder Structure

```text
.
├── backend/                 # FastAPI routes, schemas, inference pipeline, SQLite history
│   ├── api/                 # App setup, middleware, route modules
│   ├── core/                # Settings, errors, feature contracts
│   ├── services/            # Model loading, preprocessing, inference and analysis
│   └── requirements.txt     # Backend Python dependencies
├── data/
│   ├── raw/                 # C-MAPSS source files (repository also contains FD003/FD004)
│   └── processed/           # Sequence arrays and fitted preprocessing artifacts
├── experiments/             # TCN experiments and selected FD001 checkpoint
├── frontend/                # React/TypeScript/Vite application
├── logs/                    # Training histories
├── models/                  # Saved FD001 and FD002 checkpoints/configuration
├── reports/                 # Test metrics, uncertainty and explainability reports
├── src/                     # Dataset, model, training, evaluation and XAI code
├── tests/                   # Backend and frontend-adjacent test sources
└── README.md
```

The backend currently exposes only FD001 and FD002 even though raw FD003 and FD004 files are present. The backend uses these preprocessing artifacts: `data/processed/fd001_preprocessor.joblib` and `data/processed/FD002/fd002_preprocessor.joblib`. The FD001 corrected official-test metadata is in `reports/FD001/corrected_official_test/`; FD002 official-test metrics are in `reports/FD002/official_test/`.

## Supported Datasets

The application supports the NASA C-MAPSS **FD001** and **FD002** subsets. Input columns use the named raw feature contract shown below. `cycle` is required as an additional column. An optional `engine_id` column is accepted only when it identifies one engine throughout the file.

| Dataset | Required raw feature columns | Model input channels |
|---|---|---:|
| FD001 | `setting_1`, `setting_2`, `setting_3`, `sensor_2`, `sensor_3`, `sensor_4`, `sensor_6`, `sensor_7`, `sensor_8`, `sensor_9`, `sensor_10`, `sensor_11`, `sensor_12`, `sensor_13`, `sensor_14`, `sensor_15`, `sensor_17`, `sensor_20`, `sensor_21` | 18 |
| FD002 | `setting_1`, `setting_2`, `setting_3`, and `sensor_1` through `sensor_21` | 24 |

FD001 requires 19 named raw features because `sensor_10` is preserved in model channel order but is not part of the scaler input. The saved preprocessing contract handles this distinction. Do not manually normalize input data; the backend applies the repository's saved training-time transform.

## Implemented Models

Seven checkpoints are configured for inference:

| Dataset | Model choices |
|---|---|
| FD001 | LSTM, TCN baseline, selected TCN, XGBoost |
| FD002 | LSTM, TCN, XGBoost |

Neural networks consume 30-cycle windows with 18 FD001 or 24 FD002 channels. Shorter histories are left-padded by repeating the first processed row; histories longer than 30 rows are truncated to their most recent 30 rows. XGBoost receives sequence summaries: latest value, mean, standard deviation, minimum, maximum, and slope for each model channel. The concrete checkpoint paths are registered in `backend/services/pipeline.py`.

## Model Training and Evaluation Methodology

Training, tuning, preprocessing, and evaluation scripts are under `src/`; experimental TCN configurations are under `experiments/`. Validation-selected model configurations and fitted preprocessors are saved and reused for inference. Backend startup loads checkpoints on CPU and does not retrain or refit preprocessing.

Reported official-test results use the benchmark's uncapped official RUL labels. FD001 results below use the repository's corrected, channel-aligned official-test evaluation (`reports/FD001/corrected_official_test/metrics.json`). FD002 results use `reports/FD002/official_test/metrics.json`. Metrics are reported as supplied by the project artifacts; lower MAE, RMSE, and NASA PHM score are better, while higher R² is better. NASA PHM score is an asymmetric penalty, so its scale is not directly comparable to MAE or RMSE.

## Official Test Dataset Results

### FD001

| Model | MAE | RMSE | R² | NASA PHM Score |
|---|---:|---:|---:|---:|
| LSTM | 11.9091 | 15.8598 | 0.8543 | 425.4945 |
| XGBoost | **11.1300** | **14.6097** | **0.8764** | **351.1186** |
| TCN Baseline | 12.6561 | 17.0688 | 0.8313 | 567.7200 |
| Selected TCN | 11.8788 | 15.8122 | 0.8552 | 458.5105 |

### FD002

| Model | MAE | RMSE | R² | NASA PHM Score |
|---|---:|---:|---:|---:|
| LSTM | 18.4486 | 27.7372 | 0.7340 | 16473.8457 |
| XGBoost | **17.5191** | **26.5411** | **0.7564** | **7387.7675** |
| TCN | 19.3640 | 28.8854 | 0.7115 | 12877.0298 |

XGBoost achieved the strongest aggregate result on both datasets across the four listed metrics. FD002 is more challenging: each model has higher MAE and RMSE and lower R² than its FD001 counterpart, and NASA PHM scores are substantially larger. These benchmark results do not establish performance on real aircraft or other operating environments.

## Explainable AI

The explain endpoint uses **TreeSHAP** for XGBoost and **Integrated Gradients** for LSTM/TCN models. The frontend presents feature attribution for the selected model and input sequence. Attribution describes how a model output relates to its inputs under the selected method; it does not establish physical cause, sensor validity, or a maintenance diagnosis. Example generated artifacts are stored under `reports/explainability/` and `reports/explainability_v2/`.

## Uncertainty Estimation and Calibration

Neural model uncertainty uses 50 stochastic **Monte Carlo Dropout** passes. For XGBoost, the backend returns a frozen validation-calibrated local residual-scale estimate. Calibration artifacts are in `reports/uncertainty/`; the backend verifies the saved calibration file's SHA-256 and pass count at startup.

Intervals are estimates based on validation data, not guarantees. Validation-calibrated intervals can under-cover held-out test data, especially FD002, where the official test distribution and uncapped targets are more challenging than capped validation targets. A narrow interval should not be interpreted as proof that a prediction is correct.

## Backend Architecture and API Endpoints

`backend/api/main.py` creates the FastAPI application, installs request-size and CORS middleware, registers route modules, and initializes the inference pipeline and local SQLite store during startup. `backend/services/pipeline.py` validates feature names and values, applies saved preprocessing, loads model checkpoints, and runs analysis. The default API binds to `127.0.0.1:8000` for local development.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service identity and docs link |
| GET | `/health` | Process liveness check |
| GET | `/api/system/status` | Loaded model, preprocessor, and calibration status |
| GET | `/api/models` | List available models and unavailable components |
| GET | `/api/models/{dataset}` | List models for FD001 or FD002 |
| POST | `/api/predict` | Predict from named JSON sequence or CSV text request |
| POST | `/api/predict/csv` | Multipart single-engine CSV prediction |
| POST | `/api/compare` | Run all available models on the same input sequence |
| POST | `/api/uncertainty` | Return uncertainty estimate for a model and sequence |
| POST | `/api/explain` | Return TreeSHAP or Integrated Gradients attribution |
| POST | `/api/sensor-analysis` | Return descriptive statistics for submitted sensors |
| POST | `/api/maintenance-status` | Apply request-supplied illustrative RUL thresholds |
| GET | `/api/history` | List local prediction metadata (`limit` 1–500, `offset` ≥ 0) |
| GET | `/api/history/{prediction_id}` | Retrieve one history record |
| DELETE | `/api/history/{prediction_id}` | Delete one history record |

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs` while the service runs. The maintenance-status endpoint explicitly marks its caller-provided thresholds as not scientifically validated.

## Frontend Pages and Functionality

The React application is defined in `frontend/src/App.tsx` and provides these routes:

| Route | Page | Functionality |
|---|---|---|
| `/` | Dashboard | Backend status, loaded models, datasets, and recent prediction records |
| `/predict` | RUL Prediction | Upload one engine CSV and request prediction from a selected model |
| `/compare` | Model Comparison | Compare available model estimates for one shared sequence |
| `/uncertainty` | Uncertainty Analysis | View predictive spread and calibrated interval output |
| `/explain` | Explainable AI | View model feature attribution |
| `/sensors` | Sensor Analytics | Explore submitted sequence statistics |
| `/history` | Prediction History | Browse, inspect, and delete local metadata records |

## System Requirements

- Windows 11 PowerShell (commands below are written for Windows).
- Python with compatibility for the pinned dependency ranges in `backend/requirements.txt` (the inspected project environment uses Python 3.11).
- Node.js and npm compatible with the included lockfile and Vite 6 toolchain.
- Disk space for Python packages, npm dependencies, checkpoints, datasets, and reports.
- CPU is supported for backend inference; no GPU is required by the application startup path.

## Installation Instructions

Open PowerShell in the repository root. Create and activate a Python virtual environment, install backend dependencies, and install frontend dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
Set-Location frontend
npm ci
Set-Location ..
```

The repository currently includes `.venv` and `frontend/node_modules`, but creating a fresh environment and running `npm ci` is the reproducible setup for a new checkout. If PowerShell blocks activation under the machine's execution policy, invoke the environment interpreter directly as shown below instead of changing system policy.

## Backend Setup

From the project root, start the API in a dedicated PowerShell terminal:

```powershell
$env:FRONTEND_ORIGIN = "http://localhost:5173"
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

The default frontend origin is already `http://localhost:5173`; the environment variable is included to make the local CORS setting explicit. Optional history database path configuration is available through `PREDICTIVE_MAINTENANCE_HISTORY_DB`. Check `/health`, `/api/system/status`, and `/docs` after startup.

## Frontend Setup

In a second PowerShell terminal, from the repository root:

```powershell
Set-Location frontend
npm run dev -- --host 127.0.0.1
```

Open the Vite URL printed in the terminal (normally `http://localhost:5173`). The client defaults to `http://127.0.0.1:8000`; `VITE_API_URL` can override that API base URL when the frontend is built or started.

## How to Run the Application

1. Start the backend using the command in **Backend Setup** and leave that terminal running.
2. Start the frontend using the command in **Frontend Setup** in another terminal.
3. Open the local Vite address and confirm the dashboard reports a connected backend and loaded models.
4. Use the API docs at `http://127.0.0.1:8000/docs` if you need to inspect request and response schemas.

The application performs inference on uploaded historical CSV sensor sequences. “Live inference” in the UI means a request is computed when submitted; it does not mean live aircraft telemetry monitoring.

## How to Use the System

1. Open **RUL Prediction**, **Model Comparison**, **Uncertainty Analysis**, **Explainable AI**, or **Sensor Analytics**.
2. Select FD001 or FD002 and upload a CSV containing one engine's cycle-ordered sensor history.
3. For prediction, select one available model. Analysis pages invoke their corresponding backend endpoint.
4. Review the returned estimate or analysis with its dataset and model context.
5. Open **Prediction History** to inspect or remove stored prediction metadata.

## CSV Input Format and Validation Rules

Use a UTF-8 comma-separated file with a header, one row per cycle, and all required dataset feature columns from the dataset table above. `cycle` is mandatory. `engine_id` is optional; if present it must be a positive integer and remain the same on every row. Input must represent a single engine.

Validation rules implemented in the frontend and/or backend:

- File extension must be `.csv`; encoding must be UTF-8 (an optional UTF-8 BOM is accepted).
- Required feature names must be present; duplicate or unexpected columns are rejected. The only optional extra column is `engine_id`.
- Sensor values must parse as finite numbers; missing values, NaN, and infinity are rejected.
- Cycle values must be positive integers in strictly increasing order.
- Maximum CSV content size is **1,000,000 bytes**; maximum row count is **10,000 data rows**.
- The HTTP request body limit is **1,100,000 bytes**.
- At least one data row is required. The backend turns the history into a 30-cycle window by repeating the first processed row for left padding or retaining the most recent 30 rows for longer input.

Example header (FD001):

```csv
cycle,setting_1,setting_2,setting_3,sensor_2,sensor_3,sensor_4,sensor_6,sensor_7,sensor_8,sensor_9,sensor_10,sensor_11,sensor_12,sensor_13,sensor_14,sensor_15,sensor_17,sensor_20,sensor_21
```

Example header (FD002):

```csv
cycle,setting_1,setting_2,setting_3,sensor_1,sensor_2,sensor_3,sensor_4,sensor_5,sensor_6,sensor_7,sensor_8,sensor_9,sensor_10,sensor_11,sensor_12,sensor_13,sensor_14,sensor_15,sensor_16,sensor_17,sensor_18,sensor_19,sensor_20,sensor_21
```

The application does not require a target RUL column for inference. Do not combine rows from multiple engines in one upload.

## Security Considerations

- The documented backend command binds to loopback (`127.0.0.1`) for local development.
- Authentication, authorization, and rate limiting are not implemented. Do not expose this development service directly to an untrusted network.
- CORS restricts browser origins but is not an authentication or access-control mechanism.
- Request bodies, CSV bytes, and row counts are capped. CSV uploads are parsed in memory and are not written to disk by the prediction endpoint.
- Prediction history is stored locally in SQLite and contains prediction metadata; treat the database as local project data.
- The service loads local serialized model/preprocessing artifacts. Use trusted repository artifacts and protect write access to the project files.

## Limitations

- Results are based on simulated C-MAPSS benchmark data and may not generalize to real engines, sensors, fleets, or operating regimes.
- Only FD001 and FD002 have application inference contracts; the presence of other raw subset files does not imply application support.
- RUL estimates can be wrong and are not guaranteed failure dates or maintenance decisions.
- Validation-calibrated intervals can under-cover on held-out test data, particularly FD002.
- The backend accepts one engine's history per request and retains only the latest 30 processed cycles for inference.
- The current local development setup has no authentication or rate limiting and is not a production deployment configuration.
- The repository includes both original and corrected FD001 evaluation artifacts. The README reports corrected, feature-aligned official-test results; the older mismapped values are not used in the comparison table.

## Future Enhancements

- Add authenticated access, authorization, and rate limiting before any network deployment.
- Evaluate uncertainty calibration and robustness across additional held-out operating conditions and datasets.
- Add monitoring and drift evaluation for new data, with safeguards around any deployment use.
- Improve reproducible environment management and document model/data provenance in a release process.
- Extend data contracts and evaluation before adding further C-MAPSS subsets or external datasets.

## Disclaimer

This project is an academic research and software demonstration. Predictions, uncertainty intervals, feature attributions, sensor statistics, and illustrative maintenance thresholds are informational outputs from implemented methods. They are not certified engineering assessments, safety guarantees, or substitutes for qualified maintenance procedures and domain review.

## Acknowledgements

The work uses the NASA C-MAPSS turbofan engine degradation simulation benchmark and standard open-source scientific Python and web development libraries listed in the project dependency files. Dataset licensing and redistribution terms should be checked against the source distribution before redistributing benchmark data.
