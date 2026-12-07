"""ASGI entry point. Serve research summaries even before training has completed."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from src.config import PROJECT, load_config

from .dependencies import Deployment
from .routes import router
from .uploads import UploadLimit


def create_app(root: Path = PROJECT, config: dict | None = None, bundle: Any = None) -> FastAPI:
    """Build an app with a trusted model directory or an injected test bundle."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        project_config = root / "config.json"
        workspace_config = root / "runtime/cache/combined/config.json"
        if config is not None:
            active = config
        elif os.environ.get("MUSIC_CONFIG"):
            active = load_config()
        elif workspace_config.is_file():
            active = load_config(workspace_config)
            if project_config.is_file():
                # A saved research run predates changes to the interactive seed minimum.
                serving = load_config(project_config)["recommendation"]
                active["recommendation"]["min_favorite_songs"] = serving["min_favorite_songs"]
        else:
            active = load_config(project_config if project_config.is_file() else None)
        application.state.config = active
        application.state.deployment = Deployment(root, active, bundle)
        yield

    application = FastAPI(title="Music Discovery", version="1.0", lifespan=lifespan)
    application.add_middleware(UploadLimit)
    application.include_router(router)
    return application


app = create_app()
