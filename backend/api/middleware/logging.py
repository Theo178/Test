"""
Request / response logging middleware.

Logs method, path, status code, and elapsed time for every request.
Integrates with the stdlib logging module — log level controlled via config.
"""

import logging
import time
from collections.abc import Awaitable, Callable

from fastapi import Request, Response

logger = logging.getLogger("lorven.http")


async def logging_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Log each request with method, path, status code, and latency."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed = (time.perf_counter() - start) * 1000
        logger.exception(
            "UNHANDLED  %s %s  (%.1f ms)",
            request.method,
            request.url.path,
            elapsed,
        )
        raise
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(
        "%s  %s %s  %.1f ms",
        response.status_code,
        request.method,
        request.url.path,
        elapsed,
    )
    return response

