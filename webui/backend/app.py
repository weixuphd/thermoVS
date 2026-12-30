"""FastAPI application factory."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


def create_app():
    """Build and configure the FastAPI application."""
    app = FastAPI(title="ThermoVS API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/v1/health")
    async def health():
        return {"status": "ok", "version": "0.1.0"}

    from webui.backend.api.predict import router as predict_router
    from webui.backend.api.screening import router as screening_router
    from webui.backend.api.targets import router as targets_router

    app.include_router(predict_router, prefix="/api/v1")
    app.include_router(screening_router, prefix="/api/v1")
    app.include_router(targets_router, prefix="/api/v1")

    # Serve the built React frontend (webui/frontend/dist) when present,
    # so a single uvicorn process hosts both API and UI.
    dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if dist.is_dir():
        from fastapi.staticfiles import StaticFiles
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="ui")

    return app
