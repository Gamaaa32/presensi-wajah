"""FastAPI application: startup (lifespan), health endpoint, routers, static files."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.db import init_db
from app.routers import recognize

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the server starts (before the yield) and once when it stops (after)."""
    settings = get_settings()
    init_db(settings.db_path)
    # Loads the face model + gallery once, in a background thread; /api/health shows when it is done.
    app.state.recognition = recognize.start_model_loading(settings)
    yield


app = FastAPI(title="PresensiWajah", lifespan=lifespan)
app.include_router(recognize.router)


# Plain `def` (not `async def`) so FastAPI runs it in a threadpool and never blocks the event loop.
@app.get("/api/health")
def health() -> dict:
    state = app.state.recognition
    body = {"status": "ok", "model_ready": state.model_ready}
    if state.model_error:
        body["model_error"] = state.model_error
    return body


# Mounted last, on "/", so it does not shadow the /api/* routes registered above.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
