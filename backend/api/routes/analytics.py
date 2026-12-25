from fastapi import APIRouter, Depends

from backend.api.dependencies import pipeline
from backend.core.errors import BackendError
from backend.schemas.api import (InferenceRequest, MaintenanceRequest, MaintenanceResponse,
                                 SensorAnalysisRequest, SensorAnalysisResponse)

router = APIRouter(prefix="/api", tags=["analytics"])


@router.post("/sensor-analysis", response_model=SensorAnalysisResponse, summary="Analyze sensor sequence", description="Computes descriptive raw-value statistics and recent changes after validating the dataset feature contract.")
def sensor_analysis(request: SensorAnalysisRequest, service=Depends(pipeline)):
    _, metadata, rows = service.prepare_request(request.dataset, request.sequence, request.csv_text)
    result = service.sensor_analysis(rows)
    return {"dataset": request.dataset, "metadata": metadata, **result}


@router.post("/maintenance-status", response_model=MaintenanceResponse, summary="Classify maintenance urgency", description="Applies configurable RUL thresholds supplied with the request. Defaults are illustrative and not validated industrial failure limits.")
def maintenance_status(request: MaintenanceRequest):
    if request.predicted_rul <= request.urgent_threshold:
        status = "urgent"
    elif request.predicted_rul <= request.warning_threshold:
        status = "warning"
    else:
        status = "normal"
    return {"status": status, "predicted_rul": request.predicted_rul,
            "thresholds": {"urgent": request.urgent_threshold, "warning": request.warning_threshold},
            "thresholds_are_scientifically_validated": False,
            "note": "Thresholds are user-configurable screening values, not validated industrial failure limits."}
