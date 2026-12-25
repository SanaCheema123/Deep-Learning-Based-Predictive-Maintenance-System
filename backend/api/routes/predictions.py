from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, UploadFile

from backend.api.dependencies import history, pipeline
from backend.core.errors import BackendError
from backend.schemas.api import (CompareRequest, CompareResponse, ExplainResponse, InferenceRequest,
                                 PredictResponse, UncertaintyResponse)

router = APIRouter(prefix="/api", tags=["prediction"])


def prepare(service, request):
    return service.prepare_request(request.dataset, request.sequence, request.csv_text)


@router.post("/predict", response_model=PredictResponse, summary="Predict remaining useful life", description="Preprocesses one named raw sensor sequence using saved training-only artifacts and runs one existing CPU checkpoint.")
def predict(request: InferenceRequest, service=Depends(pipeline), store=Depends(history)):
    seq, metadata, _ = prepare(service, request)
    name = service.resolve_name(request.dataset, request.model)
    value = service.predict(request.dataset, name, seq)
    record = store.add(request.dataset, name, value, metadata)
    return {"prediction_id": record["prediction_id"], "dataset": request.dataset, "model": name,
            "predicted_rul": value, "metadata": metadata}


@router.post("/predict/csv", response_model=PredictResponse, summary="Predict from a single-engine CSV upload",
             description="Accepts a UTF-8 CSV upload. It must contain exactly one engine, increasing integer cycles, and the dataset's full named raw feature set; no file is written to disk.")
async def predict_csv(dataset: str = Form(...), model: str = Form(...), file: UploadFile = File(...),
                      service=Depends(pipeline), store=Depends(history)):
    if Path(file.filename or "").suffix.lower() != ".csv":
        raise BackendError(400, "unsupported_file_format", "Unsupported file format. Please upload a .csv file.")
    if dataset.upper() not in ("FD001", "FD002"):
        raise BackendError(422, "unsupported_dataset", "Dataset must be FD001 or FD002")
    payload = await file.read(service.settings.max_csv_bytes + 1)
    if len(payload) > service.settings.max_csv_bytes:
        raise BackendError(413, "csv_too_large", "CSV upload exceeds the configured size limit")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BackendError(422, "invalid_csv_encoding", "CSV upload must use UTF-8 encoding") from exc
    request = InferenceRequest(dataset=dataset.upper(), model=model, csv_text=text)
    seq, metadata, _ = prepare(service, request)
    name = service.resolve_name(request.dataset, request.model)
    value = service.predict(request.dataset, name, seq)
    record = store.add(request.dataset, name, value, metadata)
    return {"prediction_id": record["prediction_id"], "dataset": request.dataset, "model": name,
            "predicted_rul": value, "metadata": metadata}


@router.post("/compare", response_model=CompareResponse, summary="Compare models", description="Runs every available model for a dataset on the same preprocessed sequence.")
def compare(request: CompareRequest, service=Depends(pipeline), store=Depends(history)):
    seq, metadata, _ = prepare(service, request)
    names = service.available_models(request.dataset)
    if not names:
        raise BackendError(503, "no_models_available", f"No models are available for {request.dataset}")
    predictions = []
    for name in names:
        value = service.predict(request.dataset, name, seq)
        record = store.add(request.dataset, name, value, metadata)
        predictions.append({"prediction_id": record["prediction_id"], "model": name, "predicted_rul": value})
    return {"dataset": request.dataset, "predictions": predictions,
            "shared_input_metadata": metadata, "comparable_input": True}


@router.post("/uncertainty", response_model=UncertaintyResponse, summary="Estimate prediction uncertainty", description="Returns 50-pass MC Dropout uncertainty or the frozen validation-calibrated local residual scale for XGBoost.")
def uncertainty(request: InferenceRequest, service=Depends(pipeline), store=Depends(history)):
    seq, metadata, _ = prepare(service, request)
    name = service.resolve_name(request.dataset, request.model)
    result = service.uncertainty(request.dataset, name, seq)
    record = store.add(request.dataset, name, result["mean_prediction"], metadata, result)
    return {"prediction_id": record["prediction_id"], "dataset": request.dataset, "model": name,
            "predicted_rul": result["mean_prediction"], "uncertainty": result, "metadata": metadata}


@router.post("/explain", response_model=ExplainResponse, summary="Explain a prediction", description="Returns native TreeSHAP for XGBoost or Integrated Gradients for neural models on the supplied sequence.")
def explain(request: InferenceRequest, service=Depends(pipeline)):
    seq, metadata, _ = prepare(service, request)
    name = service.resolve_name(request.dataset, request.model)
    result = service.explain(request.dataset, name, seq)
    result["input_metadata"] = metadata
    return result
