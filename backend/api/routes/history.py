from fastapi import APIRouter, Depends, HTTPException, Query

from backend.api.dependencies import history
from backend.schemas.api import DeleteHistoryResponse, HistoryListResponse, HistoryRecord

router = APIRouter(prefix="/api/history", tags=["prediction history"])


@router.get("", response_model=HistoryListResponse, summary="List prediction history", description="Returns metadata-only prediction records, newest first.")
def list_history(store=Depends(history), limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    return {"items": store.list(limit, offset), "limit": limit, "offset": offset}


@router.get("/{prediction_id}", response_model=HistoryRecord, summary="Get history record", description="Loads a prediction record by UUID.")
def get_history(prediction_id: str, store=Depends(history)):
    item = store.get(prediction_id)
    if item is None:
        raise HTTPException(404, detail={"code": "history_not_found", "message": "Prediction record was not found"})
    return item


@router.delete("/{prediction_id}", response_model=DeleteHistoryResponse, summary="Delete history record", description="Deletes one locally stored prediction record.")
def delete_history(prediction_id: str, store=Depends(history)):
    if not store.delete(prediction_id):
        raise HTTPException(404, detail={"code": "history_not_found", "message": "Prediction record was not found"})
    return {"prediction_id": prediction_id, "deleted": True}
