"""Domain exceptions and their mapping to HTTP responses."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class DomainError(Exception):
    status_code = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidImageError(DomainError):
    status_code = 422


class UploadTooLargeError(DomainError):
    status_code = 413


class UnknownMethodError(DomainError):
    status_code = 422


class MethodUnavailableError(DomainError):
    status_code = 409


class InvalidParamsError(DomainError):
    status_code = 422


class JobNotFoundError(DomainError):
    status_code = 404


class ImageNotReadyError(DomainError):
    status_code = 404


class JobBusyError(DomainError):
    status_code = 409


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(DomainError)
    async def _handle_domain_error(_: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})
