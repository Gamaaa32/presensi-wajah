"""Shared fixtures for API tests: fake face engine, isolated settings and database."""

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.routers import recognize as recognize_module


class FakeEngine:
    """Stands in for FaceEngine. Each embed() call returns the next queued face list ([] when empty)."""

    def __init__(self):
        self.queue = []
        self.calls = 0

    def embed(self, image):
        self.calls += 1
        return self.queue.pop(0) if self.queue else []


@pytest.fixture(autouse=True)
def _never_load_real_model(monkeypatch):
    """Safety net: no fast test may load DeepFace/TensorFlow by accident."""
    monkeypatch.setattr(recognize_module, "create_engine", lambda settings: FakeEngine())


@pytest.fixture
def fake_engine(monkeypatch):
    engine = FakeEngine()
    monkeypatch.setattr(recognize_module, "create_engine", lambda settings: engine)
    return engine


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    """Temporary database + fixed settings, so a developer's .env never changes test results."""
    path = tmp_path / "test.db"
    for key, value in {
        "DB_PATH": str(path),
        "MODEL_NAME": "Facenet512",
        "DETECTOR_BACKEND": "opencv",
        "THRESHOLD": "0.30",
        "GALLERY_STRATEGY": "min",
        "CONFIRM_FRAMES": "3",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("DEV", raising=False)
    get_settings.cache_clear()
    yield path
    get_settings.cache_clear()


@pytest.fixture
def start_app(db_path):
    """Return a function that starts the app (runs the lifespan) and, by default, waits for the model loader."""
    from app.main import app

    clients = []

    def _start(wait: bool = True) -> TestClient:
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        if wait:
            app.state.recognition.loader.join(timeout=5)
        return client

    yield _start
    for client in clients:
        client.__exit__(None, None, None)
