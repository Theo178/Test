"""
Global exception handler middleware.

Maps domain exceptions to consistent HTTP JSON error responses.
Add new exc_type → status_code mappings here as domain errors are introduced.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("lorven.errors")


def _error_body(status: int, detail: str) -> dict:
    """Consistent error envelope: {error: {status, detail}}."""
    return {"error": {"status": status, "detail": detail}}


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all global exception handlers to the FastAPI app instance."""

    @app.exception_handler(RuntimeError)
    async def runtime_error_handler(request: Request, exc: RuntimeError) -> JSONResponse:
        logger.error("RuntimeError on %s: %s", request.url.path, exc)
        return JSONResponse(status_code=500, content=_error_body(500, str(exc)))

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        logger.warning("ValueError on %s: %s", request.url.path, exc)
        return JSONResponse(status_code=422, content=_error_body(422, str(exc)))

    @app.exception_handler(FileNotFoundError)
    async def not_found_handler(request: Request, exc: FileNotFoundError) -> JSONResponse:
        logger.warning("FileNotFoundError on %s: %s", request.url.path, exc)
        return JSONResponse(status_code=404, content=_error_body(404, str(exc)))

    @app.exception_handler(Exception)
    async def generic_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s", request.url.path)
        return JSONResponse(
            status_code=500, content=_error_body(500, "Internal server error")
        )

