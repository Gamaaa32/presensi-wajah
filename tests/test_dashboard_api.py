"""GET /api/config, GET /api/attendance/summary and the admin pages themselves."""

import re

import pytest

from app.config import get_settings
from tests.test_sessions import add_attendance, add_person, add_session

ADMIN_PAGES = ["/admin", "/admin/register", "/admin/rekap"]


# ---- /api/config ------------------------------------------------------------------------------

def test_config_requires_login(start_app, admin_env):
    assert start_app().get("/api/config").status_code == 401


def test_config_shows_the_active_settings(admin_client):
    assert admin_client.get("/api/config").json() == {
        "model": "Facenet512",
        "detector": "opencv",
        "threshold": 0.30,
        "threshold_is_default": False,  # conftest sets THRESHOLD=0.30 explicitly
        "gallery_strategy": "min",
        "confirm_frames": 3,
    }


@pytest.mark.parametrize("model, expected", [("Facenet512", 0.30), ("ArcFace", 0.68)])
def test_config_flags_the_model_default_threshold(admin_client, monkeypatch, model, expected):
    monkeypatch.setenv("THRESHOLD", "")
    monkeypatch.setenv("MODEL_NAME", model)
    get_settings.cache_clear()
    body = admin_client.get("/api/config").json()
    assert (body["threshold"], body["threshold_is_default"], body["model"]) == (expected, True, model)


def test_config_cannot_be_changed_from_the_web(admin_client):
    for method in ("put", "post", "patch", "delete"):
        assert getattr(admin_client, method)("/api/config").status_code == 405


# ---- /api/attendance/summary ------------------------------------------------------------------

def test_summary_requires_login(start_app, admin_env):
    assert start_app().get("/api/attendance/summary").status_code == 401


def test_summary_without_members_is_empty(admin_client):
    assert admin_client.get("/api/attendance/summary").json() == []


def test_summary_counts_attended_and_total_sessions(admin_client, db_path):
    add_person(db_path, 1, "2902625921", "Efraim", created_at="2026-11-01 08:00:00")
    add_person(db_path, 2, "2902565512", "Christofer", created_at="2026-11-01 08:00:00")
    add_person(db_path, 3, "2902648553", "Nyoman", created_at="2026-11-20 08:00:00")  # after S1 and S2 ended
    s1 = add_session(db_path, "S1", started="2026-11-18 09:00:00", ended="2026-11-18 10:00:00")
    s2 = add_session(db_path, "S2", started="2026-11-19 09:00:00", ended="2026-11-19 10:00:00")
    add_session(db_path, "S3 (terbuka)", started="2026-11-21 09:00:00")
    add_attendance(db_path, s1, 1, "2026-11-18 09:10:00", 0.1)
    add_attendance(db_path, s2, 1, "2026-11-19 09:10:00", 0.1)
    add_attendance(db_path, s1, 2, "2026-11-18 09:12:00", 0.1)

    summary = {r["name"]: (r["attended"], r["total_sessions"]) for r in admin_client.get("/api/attendance/summary").json()}

    assert summary == {
        "Efraim": (2, 3),      # S1, S2 and the open S3 count; attended two of them
        "Christofer": (1, 3),
        "Nyoman": (0, 1),      # registered after S1 and S2 ended: only the open S3 counts
    }


def test_summary_counts_a_session_the_member_attended_even_if_registered_later(admin_client, db_path):
    add_person(db_path, 1, "2902625921", "Efraim", created_at="2026-12-01 08:00:00")
    s1 = add_session(db_path, "S1", started="2026-11-18 09:00:00", ended="2026-11-18 10:00:00")
    add_attendance(db_path, s1, 1, "2026-11-18 09:10:00", 0.1)
    row = admin_client.get("/api/attendance/summary").json()[0]
    assert (row["attended"], row["total_sessions"]) == (1, 1)


def test_summary_keeps_registration_order_and_fields(admin_client, db_path):
    add_person(db_path, 2, "2902565512", "Christofer")
    add_person(db_path, 1, "2902625921", "Efraim")
    body = admin_client.get("/api/attendance/summary").json()
    assert [r["person_id"] for r in body] == [1, 2]
    assert set(body[0]) == {"person_id", "nim", "name", "attended", "total_sessions"}


# ---- admin pages ------------------------------------------------------------------------------

@pytest.mark.parametrize("path", ADMIN_PAGES)
def test_admin_pages_open_after_login(admin_client, path):
    response = admin_client.get(path, follow_redirects=False)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"


def _assert_assets_exist(client, path):
    html = client.get(path, follow_redirects=False).text
    assets = re.findall(r'(?:src|href)="(/(?:js|css)/[^"]+)"', html)
    assert assets, f"{path} references no js/css at all"
    for asset in assets:
        assert client.get(asset).status_code == 200, f"{path} references missing {asset}"


@pytest.mark.parametrize("path", ADMIN_PAGES)
def test_every_script_and_stylesheet_an_admin_page_uses_exists(admin_client, path):
    _assert_assets_exist(admin_client, path)


def test_login_page_assets_exist(start_app, admin_env):
    _assert_assets_exist(start_app(), "/admin/login")  # the login page is public: no session needed


def test_admin_pages_share_the_navigation_script(admin_client):
    for path in ADMIN_PAGES:
        assert "/js/admin.js" in admin_client.get(path).text


# ---- browser cache ----------------------------------------------------------------------------

@pytest.mark.parametrize("path", ["/", "/js/register.js", "/js/kiosk.js", "/css/app.css"])
def test_pages_and_assets_are_revalidated(start_app, path):
    """Without this header browsers kept running an old script with a new page after an update."""
    client = start_app()
    response = client.get(path)
    assert response.headers["cache-control"] == "no-cache"
    again = client.get(path, headers={"If-None-Match": response.headers["etag"]})
    assert again.headers["cache-control"] == "no-cache"  # also on 304 Not Modified


def test_unchanged_script_is_not_downloaded_again(start_app):
    client = start_app()
    etag = client.get("/js/register.js").headers["etag"]
    assert client.get("/js/register.js", headers={"If-None-Match": etag}).status_code == 304
