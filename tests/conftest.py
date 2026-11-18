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
        "FACES_DIR": str(tmp_path / "faces"),  # never write into the real data/faces during tests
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


ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "rahasia-uji-123"


@pytest.fixture
def admin_env(db_path, monkeypatch):
    """Known admin credentials for tests (the developer's real .env is never used)."""
    import bcrypt

    monkeypatch.setenv("ADMIN_USERNAME", ADMIN_USERNAME)
    monkeypatch.setenv(
        "ADMIN_PASSWORD_HASH", bcrypt.hashpw(ADMIN_PASSWORD.encode(), bcrypt.gensalt(rounds=4)).decode("ascii")
    )
    monkeypatch.setenv("SECRET_KEY", "kunci-rahasia-untuk-tes-0123456789abcdef")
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


@pytest.fixture
def admin_client(start_app, admin_env):
    """A client that is already logged in as admin."""
    client = start_app()
    response = client.post("/api/auth/login", json={"username": ADMIN_USERNAME, "password": ADMIN_PASSWORD})
    assert response.status_code == 200
    return client
