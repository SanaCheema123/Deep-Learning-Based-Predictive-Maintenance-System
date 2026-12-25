from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class InferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: Literal["FD001", "FD002"]
    model: str = Field(min_length=1, max_length=40)
    sequence: list[dict[str, Any]] | None = Field(default=None, min_length=1, max_length=10000,
                                                    description="Raw rows keyed by exact feature names; every row must include a strictly increasing integer cycle.")
    csv_text: str | None = Field(default=None, max_length=1_000_000,
                                 description="Single-engine CSV text with cycle and named raw feature columns.")

    @model_validator(mode="after")
    def exactly_one_input(self):
        if (self.sequence is None) == (self.csv_text is None):
            raise ValueError("Provide exactly one of sequence or csv_text")
        return self


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: Literal["FD001", "FD002"]
    sequence: list[dict[str, Any]] | None = Field(default=None, min_length=1, max_length=10000)
    csv_text: str | None = Field(default=None, max_length=1_000_000)

    @model_validator(mode="after")
    def exactly_one_input(self):
        if (self.sequence is None) == (self.csv_text is None):
            raise ValueError("Provide exactly one of sequence or csv_text")
        return self


class SensorAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: Literal["FD001", "FD002"]
    sequence: list[dict[str, Any]] | None = Field(default=None, min_length=1, max_length=10000)
    csv_text: str | None = Field(default=None, max_length=1_000_000)

    @model_validator(mode="after")
    def exactly_one_input(self):
        if (self.sequence is None) == (self.csv_text is None):
            raise ValueError("Provide exactly one of sequence or csv_text")
        return self


class PredictResponse(BaseModel):
    prediction_id: str
    dataset: str
    model: str
    predicted_rul: float
    metadata: dict[str, Any]


class ModelInfo(BaseModel):
    dataset: str
    model: str
    available: bool
    checkpoint_sha256: str
    input_features: int
    sequence_length: int
    kind: str
    config: dict[str, Any]


class ModelListResponse(BaseModel):
    models: list[ModelInfo]
    unavailable: dict[str, str]


class RootResponse(BaseModel):
    service: str
    status: str
    docs: str


class HealthResponse(BaseModel):
    status: str
    service: str


class SystemStatusResponse(BaseModel):
    status: str
    frontend_origin: str
    loaded_model_count: int
    models: list[ModelInfo]
    preprocessors: dict[str, bool]
    frozen_calibration_available: bool
    frozen_calibration_sha256: str | None
    errors: dict[str, str]


class DatasetModelResponse(BaseModel):
    dataset: str
    models: list[ModelInfo]
    unavailable: dict[str, str]


class ComparedPrediction(BaseModel):
    prediction_id: str
    model: str
    predicted_rul: float


class CompareResponse(BaseModel):
    dataset: str
    predictions: list[ComparedPrediction]
    shared_input_metadata: dict[str, Any]
    comparable_input: bool


class UncertaintyResponse(BaseModel):
    prediction_id: str
    dataset: str
    model: str
    predicted_rul: float
    uncertainty: dict[str, Any]
    metadata: dict[str, Any]


class ExplainResponse(BaseModel):
    dataset: str
    model: str
    predicted_rul: float
    method: str
    baseline_prediction: float
    positive_contribution_interpretation: str
    causal_claim: bool
    feature_importance: list[dict[str, Any]]
    input_metadata: dict[str, Any]
    model_config = ConfigDict(extra="allow")


class SensorAnalysisResponse(BaseModel):
    dataset: str
    metadata: dict[str, Any]
    rows: int
    features: list[dict[str, Any]]
    interpretation: str


class MaintenanceResponse(BaseModel):
    status: Literal["urgent", "warning", "normal"]
    predicted_rul: float
    thresholds: dict[str, float]
    thresholds_are_scientifically_validated: bool
    note: str


class MaintenanceRequest(BaseModel):
    predicted_rul: float = Field(ge=0, le=100000)
    warning_threshold: float = Field(default=60, ge=0, le=100000)
    urgent_threshold: float = Field(default=30, ge=0, le=100000)

    @model_validator(mode="after")
    def threshold_order(self):
        if self.urgent_threshold > self.warning_threshold:
            raise ValueError("urgent_threshold must be less than or equal to warning_threshold")
        return self


class HistoryRecord(BaseModel):
    prediction_id: str
    timestamp_utc: str
    dataset: str
    model: str
    predicted_rul: float
    uncertainty: dict[str, Any] | None
    input_metadata: dict[str, Any]


class HistoryListResponse(BaseModel):
    items: list[HistoryRecord]
    limit: int
    offset: int


class DeleteHistoryResponse(BaseModel):
    prediction_id: str
    deleted: bool


class ErrorResponse(BaseModel):
    error: dict[str, Any]
