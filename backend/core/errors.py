from __future__ import annotations

from fastapi import HTTPException


class BackendError(HTTPException):
    def __init__(self, status_code: int, code: str, message: str, details=None):
        super().__init__(status_code=status_code, detail={"code": code, "message": message, "details": details})


def unavailable(message: str, details=None):
    return BackendError(503, "service_unavailable", message, details)
