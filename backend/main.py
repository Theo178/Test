"""
LorvenAI – FastAPI application entry point.

Registers all routers, middleware, and startup/shutdown lifecycle hooks.

Run locally:
    uvicorn main:app --reload --port 8000

Run in production:
    uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
"""

import logging
import logging.config
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from api.middleware.errors import register_exception_handlers
from api.middleware.logging import logging_middleware
from api.routes import router as api_router
from core.config import settings


# ── Logging setup ────────────────────────────────────────────────────────────

def _configure_logging() -> None:
    """Configure stdlib logging for the whole application."""
    log_level = logging.DEBUG if settings.debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    # Silence noisy third-party loggers in production
    if not settings.debug:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


logger = logging.getLogger("lorven.main")


# ── Application lifecycle ─────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    """
    Startup / shutdown lifecycle hook.

    Startup:  configure logging, validate required settings, warm up connections.
    Shutdown: flush buffers, close connections.
    """
    _configure_logging()

    logger.info(
        "Starting %s v%s  [env=%s  debug=%s]",
        settings.app_name,
        settings.app_version,
        settings.environment,
        settings.debug,
    )

    # TODO: warm up DB, AI key-pool, storage directories here as services are added

    yield

    logger.info("Shutting down %s", settings.app_name)


# ── App factory ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "LorvenAI – AI-powered film previsualization platform. "
            "Script → Scene Extraction → Shot Planning → Image Generation."
        ),
        docs_url="/docs" if settings.debug else None,          # hide Swagger in production
        redoc_url="/redoc" if settings.debug else None,
        openapi_url="/openapi.json" if settings.debug else None,
        lifespan=lifespan,
    )

    # ── Middleware (outermost first) ──────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=settings.cors_allow_methods,
        allow_headers=settings.cors_allow_headers,
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(BaseHTTPMiddleware, dispatch=logging_middleware)

    # ── Exception handlers ───────────────────────────────────────────────────
    register_exception_handlers(app)

    # ── Routers ──────────────────────────────────────────────────────────────
    app.include_router(api_router, prefix="/api")

    # ── Built-in routes ──────────────────────────────────────────────────────
    @app.get("/health", tags=["System"], summary="Health check")
    async def health() -> JSONResponse:
        """
        Liveness probe.
        Returns 200 + basic metadata. Used by load balancers and container orchestrators.
        """
        return JSONResponse({
            "status": "ok",
            "app": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment,
        })

    @app.get("/", include_in_schema=False)
    async def root() -> JSONResponse:
        """Redirect hint for API consumers landing on /."""
        return JSONResponse({"message": f"Welcome to {settings.app_name} API. See /health."})

    return app


# ── ASGI app instance ─────────────────────────────────────────────────────────

app = create_app()
