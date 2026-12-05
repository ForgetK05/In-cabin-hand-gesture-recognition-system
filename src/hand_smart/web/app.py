"""FastAPI application factory with clean orchestrator lifespan."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from hand_smart.runtime import SystemOrchestrator
from .routes import build_router


def create_app(
    orchestrator: SystemOrchestrator | None = None,
    *,
    project_root: Path | None = None,
    mock_camera: bool = False,
    skip_model_load: bool = False,
) -> FastAPI:
    orch = orchestrator or SystemOrchestrator(
        project_root=project_root,
        mock_camera=mock_camera,
        skip_model_load=skip_model_load,
    )
    static_dir = Path(__file__).resolve().parent / "static"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        orch.start()
        try:
            yield
        finally:
            orch.stop()

    app = FastAPI(
        title="Hand_smart — Gesture Control & Colab Model Hub",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.orchestrator = orch
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    app.include_router(build_router(orch, static_dir))
    return app
