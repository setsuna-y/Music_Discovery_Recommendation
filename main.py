"""Start the local recommendation API with the active project configuration."""

import uvicorn

from src.config import load_config

if __name__ == "__main__":
    settings = load_config()["api"]
    uvicorn.run("src.api.app:app", host=settings["host"], port=settings["port"])
