"""FastAPI application: startup (lifespan), health endpoint, static files."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.db import init_db

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the server starts (before the yield) and once when it stops (after)."""
    settings = get_settings()
    init_db(settings.db_path)
    # The DeepFace model is loaded here in a later step; until then the server is not "ready".
    app.state.model_ready = False
    yield


app = FastAPI(title="PresensiWajah", lifespan=lifespan)


# Plain `def` (not `async def`) so FastAPI runs it in a threadpool and never blocks the event loop.
@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model_ready": app.state.model_ready}


# Mounted last, on "/", so it does not shadow the /api/* routes registered above.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
