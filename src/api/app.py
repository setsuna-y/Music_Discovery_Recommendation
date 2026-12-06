"""ASGI entry point. Serve research summaries even before training has completed."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from src.config import ROOT, load_config

from .dependencies import Service
from .routes import router
from .uploads import UploadLimit

logger = logging.getLogger(__name__)


def create_app(root: Path = ROOT, config: dict | None = None, bundle: Any = None) -> FastAPI:
    """Build an app with a trusted model directory or an injected test bundle."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.root = root
        application.state.config = config if config is not None else load_config()
        application.state.service = None
        application.state.model_error = None
        try:
            application.state.service = Service(root, application.state.config, bundle)
            logger.info(
                "Loaded recommendation catalog with %d tracks",
                len(application.state.service.matcher.rows),
            )
        except (FileNotFoundError, OSError, ValueError, KeyError, EOFError, ImportError) as exc:
            detail = (
                "Model artifacts are unavailable or incompatible. Run python -m scripts.run_pipeline "
                f"and restart the API. Detail: {exc}"
            )
            application.state.model_error = detail
            logger.warning(detail)
        yield

    application = FastAPI(title="Music Discovery", version="1.0", lifespan=lifespan)
    application.add_middleware(UploadLimit)
    application.include_router(router)
    return application


app = create_app()
