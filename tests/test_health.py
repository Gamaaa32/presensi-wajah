import threading

from app.routers import recognize as recognize_module
from tests.conftest import FakeEngine


def test_health_reports_not_ready_while_loading_then_ready(start_app, monkeypatch):
    release = threading.Event()

    def slow_engine(settings):
        release.wait(timeout=5)
        return FakeEngine()

    monkeypatch.setattr(recognize_module, "create_engine", slow_engine)
    client = start_app(wait=False)
    try:
        assert client.get("/api/health").json() == {"status": "ok", "model_ready": False}
    finally:
        release.set()
    client.app.state.recognition.loader.join(timeout=5)
    assert client.get("/api/health").json() == {"status": "ok", "model_ready": True}


def test_health_reports_model_error(start_app, monkeypatch):
    def broken_engine(settings):
        raise RuntimeError("weights missing")

    monkeypatch.setattr(recognize_module, "create_engine", broken_engine)
    body = start_app().get("/api/health").json()
    assert body["status"] == "ok"
    assert body["model_ready"] is False
    assert "weights missing" in body["model_error"]


def test_root_serves_index_page(start_app):
    response = start_app().get("/")
    assert response.status_code == 200
    assert "PresensiWajah" in response.text


def test_lifespan_creates_database(start_app, db_path):
    start_app()
    assert db_path.exists()
