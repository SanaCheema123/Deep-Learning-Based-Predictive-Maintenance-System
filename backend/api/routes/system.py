from fastapi import APIRouter, Depends

from backend.api.diagnostics import public_component_errors
from backend.api.dependencies import pipeline
from backend.services.pipeline import MODEL_PATHS
from backend.schemas.api import HealthResponse, RootResponse, SystemStatusResponse

router = APIRouter(tags=["system"])


@router.get("/", response_model=RootResponse, summary="API root", description="Returns backend identity and documentation links.")
def root():
    return {"service": "predictive-maintenance-backend", "status": "running", "docs": "/docs"}


@router.get("/health", response_model=HealthResponse, summary="Health check", description="Checks that the API process is serving requests.")
def health():
    return {"status": "ok", "service": "predictive-maintenance-backend"}


@router.get("/api/system/status", response_model=SystemStatusResponse, summary="Backend status", description="Reports loaded checkpoints, preprocessing, calibration integrity, and unavailable components.")
def status(service=Depends(pipeline)):
    complete = len(service.models) == sum(len(v) for v in MODEL_PATHS.values())
    complete = complete and all(d in service.preprocessors for d in ("FD001", "FD002")) and service.calibration is not None
    return {"status": "ok" if complete else "degraded",
            "frontend_origin": service.settings.frontend_origin, "loaded_model_count": len(service.models),
            "models": service.model_info(), "preprocessors": {d: d in service.preprocessors for d in ("FD001", "FD002")},
            "frozen_calibration_available": service.calibration is not None,
            "frozen_calibration_sha256": service.calibration_sha256,
            "errors": public_component_errors(service.errors)}
