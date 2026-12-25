from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.core.config import settings
from backend.core.feature_contracts import FD001_REQUIRED_RAW_FEATURES, FD002_FEATURES
from backend.schemas.api import (CompareResponse, ExplainResponse, MaintenanceResponse, ModelListResponse,
                                 PredictResponse, SensorAnalysisResponse, UncertaintyResponse)
from backend.storage.history import HistoryStore


def make_sequence(dataset: str, length: int = 30):
    rng = np.random.default_rng(2026)
    features = FD001_REQUIRED_RAW_FEATURES if dataset == "FD001" else FD002_FEATURES
    rows = []
    for cycle in range(1, length + 1):
        row = {name: float(rng.normal(0, 0.02) if name.startswith("setting_") else rng.normal(100, 20))
               for name in features}
        row["cycle"] = cycle
        rows.append(row)
    return rows


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    cfg = replace(settings, history_path=tmp_path_factory.mktemp("backend-history") / "history.sqlite3")
    with TestClient(create_app(cfg)) as test_client:
        yield test_client


def test_backend_startup_health_status_and_docs(client):
    assert client.get("/").status_code == 200
    assert client.get("/health").json()["status"] == "ok"
    status = client.get("/api/system/status").json()
    assert status["loaded_model_count"] == 7
    assert status["preprocessors"] == {"FD001": True, "FD002": True}
    assert status["frozen_calibration_available"] is True
    docs = client.get("/openapi.json")
    assert docs.status_code == 200
    assert "/api/predict" in docs.json()["paths"]
    assert "project_root" not in status
    assert all("checkpoint" not in model for model in status["models"])


def test_model_availability(client):
    assert len(ModelListResponse.model_validate(client.get("/api/models").json()).models) == 7
    assert len(client.get("/api/models/FD001").json()["models"]) == 4
    assert len(client.get("/api/models/FD002").json()["models"]) == 3
    assert client.get("/api/models/FD003").status_code == 404


@pytest.mark.parametrize("dataset", ["FD001", "FD002"])
def test_valid_inputs_and_padding(client, dataset):
    pre = client.app.state.pipeline.preprocessors[dataset]
    if dataset == "FD001":
        before = pre["scaler"].mean_.copy()
    else:
        before = pre["setting_scaler"].mean_.copy()
        sensor_before = {k: v.mean_.copy() for k, v in pre["regime_sensor_scalers"].items()}
    result = client.post("/api/predict", json={"dataset": dataset, "model": "LSTM", "sequence": make_sequence(dataset, 3)})
    assert result.status_code == 200
    response = PredictResponse.model_validate(result.json())
    assert math.isfinite(response.predicted_rul)
    assert response.metadata["left_pad_rows"] == 27
    assert len(response.metadata["feature_order"]) == (18 if dataset == "FD001" else 24)
    if dataset == "FD001":
        assert np.array_equal(before, pre["scaler"].mean_)
    else:
        assert np.array_equal(before, pre["setting_scaler"].mean_)
        assert all(np.array_equal(sensor_before[k], v.mean_) for k, v in pre["regime_sensor_scalers"].items())


@pytest.mark.parametrize("dataset,models", [
    ("FD001", ["LSTM", "TCN baseline", "TCN selected", "XGBoost"]),
    ("FD002", ["LSTM", "TCN", "XGBoost"]),
])
def test_prediction_for_each_available_model(client, dataset, models):
    sequence = make_sequence(dataset)
    for model in models:
        response = client.post("/api/predict", json={"dataset": dataset, "model": model, "sequence": sequence})
        assert response.status_code == 200, response.text
        payload = PredictResponse.model_validate(response.json())
        assert payload.dataset == dataset and payload.model == model
        assert math.isfinite(payload.predicted_rul)
        if model == "XGBoost":
            assert dataset not in client.app.state.pipeline.xgb_validation


@pytest.mark.parametrize("dataset", ["FD001", "FD002"])
def test_model_comparison(client, dataset):
    result = client.post("/api/compare", json={"dataset": dataset, "sequence": make_sequence(dataset)})
    assert result.status_code == 200
    payload = result.json()
    CompareResponse.model_validate(payload)
    assert payload["comparable_input"] is True
    assert len(payload["predictions"]) == (4 if dataset == "FD001" else 3)
    assert all(math.isfinite(item["predicted_rul"]) for item in payload["predictions"])


@pytest.mark.parametrize("dataset,models", [
    ("FD001", ["LSTM", "TCN baseline", "TCN selected", "XGBoost"]),
    ("FD002", ["LSTM", "TCN", "XGBoost"]),
])
def test_uncertainty_api_uses_frozen_calibration(client, dataset, models):
    for model in models:
        result = client.post("/api/uncertainty", json={"dataset": dataset, "model": model, "sequence": make_sequence(dataset)})
        assert result.status_code == 200, result.text
        value = result.json()["uncertainty"]
        UncertaintyResponse.model_validate(result.json())
        assert value["calibration_source"] == "frozen validation-only calibration"
        assert value["calibration_sha256"]
        assert math.isfinite(value["mean_prediction"])
        assert math.isfinite(value["standard_deviation"])
        assert set(value["calibrated_intervals"]) == {"50", "80", "90"}
        assert value["mc_passes"] == 50 if model != "XGBoost" else value["mc_passes"] is None


@pytest.mark.parametrize("dataset,models", [
    ("FD001", ["LSTM", "TCN baseline", "TCN selected", "XGBoost"]),
    ("FD002", ["LSTM", "TCN", "XGBoost"]),
])
def test_explainability_api(client, dataset, models):
    for model in models:
        result = client.post("/api/explain", json={"dataset": dataset, "model": model, "sequence": make_sequence(dataset)})
        assert result.status_code == 200, result.text
        payload = result.json()
        ExplainResponse.model_validate(payload)
        assert payload["causal_claim"] is False
        assert payload["feature_importance"]
        assert math.isfinite(payload["predicted_rul"])
        if model != "XGBoost":
            assert payload["finite"] is True
            assert payload["attribution_shape"] == [30, 18 if dataset == "FD001" else 24]
        else:
            assert payload["additivity_verified"] is True


def test_prediction_history_persistence_and_delete(client):
    response = client.post("/api/predict", json={"dataset": "FD001", "model": "LSTM", "sequence": make_sequence("FD001")})
    prediction_id = response.json()["prediction_id"]
    item = client.get(f"/api/history/{prediction_id}")
    assert item.status_code == 200
    assert "sequence" not in item.json()["input_metadata"]
    reopened = HistoryStore(client.app.state.history.path)
    assert reopened.get(prediction_id)["prediction_id"] == prediction_id
    assert any(r["prediction_id"] == prediction_id for r in client.get("/api/history").json()["items"])
    assert client.delete(f"/api/history/{prediction_id}").json()["deleted"] is True
    assert client.get(f"/api/history/{prediction_id}").status_code == 404


def test_sensor_analysis_and_maintenance_status(client):
    result = client.post("/api/sensor-analysis", json={"dataset": "FD002", "sequence": make_sequence("FD002", 5)})
    assert result.status_code == 200
    SensorAnalysisResponse.model_validate(result.json())
    assert {"mean", "standard_deviation", "minimum", "maximum", "recent_change_from_5th_latest"}.issubset(result.json()["features"][0])
    maintenance = client.post("/api/maintenance-status", json={"predicted_rul": 20, "urgent_threshold": 25, "warning_threshold": 60})
    assert maintenance.status_code == 200 and maintenance.json()["status"] == "urgent"
    MaintenanceResponse.model_validate(maintenance.json())
    assert maintenance.json()["thresholds_are_scientifically_validated"] is False
    assert client.post("/api/maintenance-status", json={"predicted_rul": 20, "urgent_threshold": 70, "warning_threshold": 60}).status_code == 422


def test_invalid_feature_cycle_and_csv_handling(client):
    incomplete = make_sequence("FD001")
    incomplete[0].pop("sensor_10")
    assert client.post("/api/predict", json={"dataset": "FD001", "model": "LSTM", "sequence": incomplete}).status_code == 422
    unordered = make_sequence("FD002")
    unordered[5]["cycle"] = 4
    assert client.post("/api/predict", json={"dataset": "FD002", "model": "LSTM", "sequence": unordered}).status_code == 422
    csv_text = pd.DataFrame(make_sequence("FD001")).to_csv(index=False)
    assert client.post("/api/predict", json={"dataset": "FD001", "model": "LSTM", "csv_text": csv_text}).status_code == 200
    frame = pd.DataFrame(make_sequence("FD001"))
    frame.loc[1, "cycle"] = 1
    bad_csv = client.post("/api/predict", json={"dataset": "FD001", "model": "LSTM", "csv_text": frame.to_csv(index=False)})
    assert bad_csv.status_code == 422
    missing_csv = client.post("/api/predict", json={"dataset": "FD001", "model": "LSTM", "csv_text": "cycle,sensor_2\n1,3"})
    assert missing_csv.status_code == 422
    missing_cycle = make_sequence("FD001")
    missing_cycle[0].pop("cycle")
    assert client.post("/api/predict", json={"dataset": "FD001", "model": "LSTM", "sequence": missing_cycle}).status_code == 422
    wrong_type = make_sequence("FD001")
    wrong_type[0]["sensor_2"] = "not-a-number"
    assert client.post("/api/predict", json={"dataset": "FD001", "model": "LSTM", "sequence": wrong_type}).status_code == 422


def test_csv_upload_endpoint(client):
    csv_text = pd.DataFrame(make_sequence("FD002", 30)).assign(engine_id=1).to_csv(index=False)
    result = client.post("/api/predict/csv", data={"dataset": "FD002", "model": "TCN"},
                         files={"file": ("engine.csv", csv_text, "text/csv")})
    assert result.status_code == 200, result.text
    assert math.isfinite(result.json()["predicted_rul"])


@pytest.mark.parametrize("filename", ["qa_unsupported_file_test.txt", "engine.json", "engine.xlsx", "engine"])
def test_csv_upload_rejects_unsupported_file_extensions(client, filename):
    result = client.post("/api/predict/csv", data={"dataset": "FD001", "model": "LSTM"},
                         files={"file": (filename, "not a CSV", "application/octet-stream")})
    assert result.status_code == 400
    assert result.json()["error"]["message"] == "Unsupported file format. Please upload a .csv file."


def test_csv_upload_accepts_uppercase_csv_extension(client):
    csv_text = pd.DataFrame(make_sequence("FD001", 30)).to_csv(index=False)
    result = client.post("/api/predict/csv", data={"dataset": "FD001", "model": "LSTM"},
                         files={"file": ("engine.CSV", csv_text, "text/csv")})
    assert result.status_code == 200, result.text
    assert math.isfinite(result.json()["predicted_rul"])


def test_csv_upload_accepts_exactly_10000_rows(client):
    columns = ["cycle", *FD001_REQUIRED_RAW_FEATURES]
    csv_text = ",".join(columns) + "\n" + "\n".join(
        f"{cycle}," + ",".join(["0"] * len(FD001_REQUIRED_RAW_FEATURES))
        for cycle in range(1, 10_001))
    result = client.post("/api/predict/csv", data={"dataset": "FD001", "model": "LSTM"},
                         files={"file": ("engine.csv", csv_text, "text/csv")})
    assert result.status_code == 200, result.text
    assert result.json()["metadata"]["input_rows"] == 10_000


def test_csv_upload_rejects_10001_rows_before_prediction(client):
    columns = ["cycle", *FD001_REQUIRED_RAW_FEATURES]
    csv_text = ",".join(columns) + "\n" + "\n".join(
        f"{cycle}," + ",".join(["0"] * len(FD001_REQUIRED_RAW_FEATURES))
        for cycle in range(1, 10_002))
    result = client.post("/api/predict/csv", data={"dataset": "FD001", "model": "LSTM"},
                         files={"file": ("engine.csv", csv_text, "text/csv")})
    assert result.status_code == 413
    assert result.json()["error"]["code"] == "csv_too_many_rows"


def test_public_diagnostics_sanitize_private_exception_text(client):
    service = client.app.state.pipeline
    private_path = r"C:\private\project\models\missing.pt"
    service.errors["FD001/LSTM"] = private_path
    entry = service.models.pop(("FD001", "LSTM"))
    try:
        status = client.get("/api/system/status").json()
        models = client.get("/api/models").json()
        assert "project_root" not in status
        assert status["errors"]["FD001/LSTM"] == "model_unavailable"
        assert models["unavailable"]["FD001/LSTM"] == "model_unavailable"
        assert private_path not in str(status)
        assert private_path not in str(models)
        assert all("checkpoint" not in model for model in models["models"])
        unavailable = client.post("/api/predict", json={
            "dataset": "FD001", "model": "LSTM", "sequence": make_sequence("FD001")})
        assert unavailable.status_code == 503
        assert private_path not in unavailable.text
    finally:
        service.models[("FD001", "LSTM")] = entry
        service.errors.pop("FD001/LSTM", None)


def test_frontend_predict_upload_rejects_txt_before_parsing(client):
    # Mirrors frontend/src/api/client.ts: dataset/model/file multipart fields and route.
    result = client.post("/api/predict/csv", data={"dataset": "FD001", "model": "LSTM"},
                         files={"file": ("qa_unsupported_file_test.txt", "not a CSV", "text/plain")})
    assert result.status_code == 400
    assert result.json()["error"]["message"] == "Unsupported file format. Please upload a .csv file."


def test_cors_and_error_envelope(client):
    cors = client.options("/api/models", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
    assert cors.headers.get("access-control-allow-origin") == "http://localhost:5173"
    invalid = client.post("/api/predict", json={"dataset": "FD001", "model": "missing", "sequence": make_sequence("FD001")})
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "unsupported_model"


def test_http_request_body_limit_returns_413_and_cors_header(client):
    limit = client.app.state.pipeline.settings.max_request_body_bytes
    response = client.post("/api/predict", content=b"x" * (limit + 1),
                           headers={"Content-Type": "application/json", "Origin": "http://localhost:5173"})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_body_too_large"
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_missing_checkpoint_returns_service_unavailable(client):
    service = client.app.state.pipeline
    entry = service.models.pop(("FD001", "LSTM"))
    try:
        result = client.post("/api/predict", json={"dataset": "FD001", "model": "LSTM", "sequence": make_sequence("FD001")})
        assert result.status_code == 503
        assert result.json()["error"]["code"] == "model_unavailable"
    finally:
        service.models[("FD001", "LSTM")] = entry

