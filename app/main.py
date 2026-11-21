"""FastAPI application: startup (lifespan), health endpoint, routers, static files."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.auth import warn_if_insecure
from app.config import get_settings
from app.db import init_db
from app.routers import auth, config_info, pages, persons, recognize, sessions

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the server starts (before the yield) and once when it stops (after)."""
    settings = get_settings()
    init_db(settings.db_path)
    warn_if_insecure(settings)
    # Loads the face model + gallery once, in a background thread; /api/health shows when it is done.
    app.state.recognition = recognize.start_model_loading(settings)
    yield


app = FastAPI(title="PresensiWajah", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(pages.router)
app.include_router(recognize.router)
app.include_router(sessions.router)
app.include_router(persons.router)
app.include_router(config_info.router)


# Plain `def` (not `async def`) so FastAPI runs it in a threadpool and never blocks the event loop.
@app.get("/api/health")
def health() -> dict:
    state = app.state.recognition
    body = {"status": "ok", "model_ready": state.model_ready}
    if state.model_error:
        body["model_error"] = state.model_error
    return body


@app.get("/", include_in_schema=False)
def kiosk_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# Only css/ and js/ are public static folders. app/static/admin/ is NOT mounted: admin pages are
# served by app/routers/pages.py, which checks the login first.
app.mount("/css", StaticFiles(directory=STATIC_DIR / "css"), name="css")
app.mount("/js", StaticFiles(directory=STATIC_DIR / "js"), name="js")
