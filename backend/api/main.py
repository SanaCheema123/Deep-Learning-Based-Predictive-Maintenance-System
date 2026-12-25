from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.api.routes import analytics, history, models, predictions, system
from backend.api.body_limit import RequestBodyLimitMiddleware
from backend.core.config import settings
from backend.services.pipeline import InferencePipeline
from backend.services.pipeline import MODEL_PATHS
from backend.storage.history import HistoryStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("predictive_maintenance.backend")


def make_lifespan(config):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = InferencePipeline(config)
        app.state.history = HistoryStore(config.history_path)
        log.info("Backend startup loaded %d of %d configured model checkpoints",
                 len(app.state.pipeline.models), sum(len(v) for v in MODEL_PATHS.values()))
        yield
    return lifespan


def create_app(config=settings) -> FastAPI:
    app = FastAPI(title="Predictive Maintenance API", version="1.0.0",
                  description="CPU inference for NASA C-MAPSS FD001 and FD002 saved models. Inputs use named raw features and saved preprocessing only.",
                  lifespan=make_lifespan(config))
    app.add_middleware(RequestBodyLimitMiddleware, max_body_bytes=config.max_request_body_bytes)
    app.add_middleware(CORSMiddleware, allow_origins=[config.frontend_origin], allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE", "OPTIONS"], allow_headers=["Content-Type", "Authorization"])
    for route in (system.router, models.router, predictions.router, history.router, analytics.router):
        app.include_router(route)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        details = [{"location": list(item.get("loc", ())), "message": item.get("msg"), "type": item.get("type")} for item in exc.errors()]
        return JSONResponse(status_code=422, content={"error": {"code": "request_validation_error", "message": "Request did not match the API schema", "details": details}})

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        detail = exc.detail
        body = detail if isinstance(detail, dict) and "code" in detail else {"code": "http_error", "message": str(detail), "details": None}
        return JSONResponse(status_code=exc.status_code, content={"error": body}, headers=exc.headers)

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        log.exception("Unhandled API error")
        return JSONResponse(status_code=500, content={"error": {"code": "internal_error", "message": "Unexpected backend error", "details": None}})

    return app


app = create_app()
