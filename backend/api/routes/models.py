from fastapi import APIRouter, Depends, HTTPException

from backend.api.diagnostics import public_component_errors
from backend.api.dependencies import pipeline
from backend.schemas.api import DatasetModelResponse, ModelListResponse

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("", response_model=ModelListResponse, summary="List models", description="Lists every available FD001/FD002 checkpoint and its saved configuration.")
def all_models(service=Depends(pipeline)):
    return {"models": service.model_info(), "unavailable": public_component_errors(service.errors)}


@router.get("/{dataset}", response_model=DatasetModelResponse, summary="List dataset models", description="Lists available models for FD001 or FD002.")
def dataset_models(dataset: str, service=Depends(pipeline)):
    normalized = dataset.upper()
    if normalized not in ("FD001", "FD002"):
        raise HTTPException(404, detail={"code": "dataset_not_found", "message": "Dataset must be FD001 or FD002"})
    return {"dataset": normalized, "models": service.model_info(normalized),
            "unavailable": public_component_errors(
                {k: v for k, v in service.errors.items() if k.startswith(normalized + "/")})}
