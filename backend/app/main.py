"""
FastAPI Application Entrypoint for AgriPredict AI.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1.routes import router as v1_router
from backend.app.core.config import get_settings
from backend.app.core.logging_config import configure_logging
from backend.app.db.seed import seed_reference_data
from backend.app.db.session import Base, SessionLocal, engine
from backend.app.models import entities  # noqa: F401 - register models


logger = configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize schema & seed lookup data cleanly on startup."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_reference_data(db)
    finally:
        db.close()
    logger.info("AgriPredict AI backend started successfully.")
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="AI-Based Crop Yield Prediction and Hybrid Farm Advisory API",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["Health"])
    def health_check():
        return {
            "status": "healthy",
            "app": settings.APP_NAME,
            "version": settings.APP_VERSION,
        }

    app.include_router(v1_router)
    return app


app = create_app()
