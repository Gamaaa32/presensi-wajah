import pytest
from fastapi.testclient import TestClient

from app.config import get_settings


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "health.db"))
    get_settings.cache_clear()
    from app.main import app

    # Using TestClient as a context manager runs the lifespan (startup/shutdown).
    with TestClient(app) as test_client:
        yield test_client
    get_settings.cache_clear()


def test_health_ok_and_model_not_ready(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_ready": False}


def test_root_serves_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "PresensiWajah" in response.text


def test_lifespan_creates_database(client, tmp_path):
    assert (tmp_path / "health.db").exists()
