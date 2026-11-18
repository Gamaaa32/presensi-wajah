"""Admin login, session cookie, protected endpoints and protected admin pages."""

import logging
from dataclasses import replace

import bcrypt
import pytest

from app import auth as auth_module
from app.auth import COOKIE_NAME, create_session_token, warn_if_insecure
from app.config import get_settings

USERNAME = "admin"
PASSWORD = "rahasia-uji-123"
SECRET = "kunci-rahasia-untuk-tes-0123456789abcdef"


def make_hash(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=4)).decode("ascii")  # 4 = fastest, for tests


@pytest.fixture
def client(start_app, monkeypatch):
    """App with known admin credentials (the developer's real .env is never used)."""
    monkeypatch.setenv("ADMIN_USERNAME", USERNAME)
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", make_hash(PASSWORD))
    monkeypatch.setenv("SECRET_KEY", SECRET)
    get_settings.cache_clear()
    return start_app()


def login(client, username=USERNAME, password=PASSWORD):
    return client.post("/api/auth/login", json={"username": username, "password": password})


# ---- the four cases required by the prompt ----------------------------------------------------

def test_admin_endpoint_without_login_is_401(client):
    response = client.get("/api/auth/me")
    assert response.status_code == 401
    assert response.json() == {"detail": "not_authenticated"}


def test_wrong_password_is_401_and_sets_no_cookie(client):
    response = login(client, password="salah-banget")
    assert response.status_code == 401
    assert "set-cookie" not in response.headers
    assert client.get("/api/auth/me").status_code == 401


def test_correct_login_gives_access_to_admin_endpoint(client):
    response = login(client)
    assert response.status_code == 200
    assert response.json() == {"username": USERNAME}
    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json() == {"username": USERNAME}


def test_logout_removes_access(client):
    login(client)
    assert client.get("/api/auth/me").status_code == 200

    response = client.post("/api/auth/logout")

    assert response.status_code == 200
    assert client.get("/api/auth/me").status_code == 401


# ---- login details ----------------------------------------------------------------------------

def test_wrong_username_and_wrong_password_look_identical(client):
    wrong_user = login(client, username="bukan-admin")
    wrong_password = login(client, password="salah")
    assert wrong_user.status_code == wrong_password.status_code == 401
    assert wrong_user.json() == wrong_password.json()  # the answer never reveals which part was wrong


def test_cookie_flags(client):
    cookie = login(client).headers["set-cookie"].lower()
    assert f"{COOKIE_NAME}=" in cookie
    assert "httponly" in cookie
    assert "samesite=lax" in cookie
    assert "path=/" in cookie
    assert f"max-age={auth_module.SESSION_MAX_AGE}" in cookie


def test_logout_clears_cookie_with_same_flags(client):
    login(client)
    cookie = client.post("/api/auth/logout").headers["set-cookie"].lower()
    assert f"{COOKIE_NAME}=" in cookie and "max-age=0" in cookie
    assert "httponly" in cookie and "samesite=lax" in cookie


def test_logout_without_login_is_harmless(client):
    assert client.post("/api/auth/logout").status_code == 200


def test_missing_or_oversized_fields_are_422(client):
    assert client.post("/api/auth/login", json={"username": USERNAME}).status_code == 422
    assert client.post("/api/auth/login", json={}).status_code == 422
    assert client.post("/api/auth/login", json={"username": USERNAME, "password": "x" * 300}).status_code == 422


def test_empty_password_is_rejected(client):
    assert login(client, password="").status_code == 401


def test_password_longer_than_bcrypt_limit_is_401_not_500(client):
    # bcrypt refuses passwords over 72 bytes with an exception; the server must answer 401, not crash.
    assert login(client, password="a" * 100).status_code == 401


def test_login_fails_when_no_hash_is_configured(client, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", "")
    get_settings.cache_clear()
    assert login(client).status_code == 401
    assert login(client, password="").status_code == 401


def test_login_fails_when_hash_is_malformed(client, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", "ini-bukan-hash-bcrypt")
    get_settings.cache_clear()
    assert login(client).status_code == 401


# ---- cookie cannot be forged or reused ---------------------------------------------------------

def _flip(token: str, index: int) -> str:
    return token[:index] + ("A" if token[index] != "A" else "B") + token[index + 1 :]


@pytest.mark.parametrize("part", ["payload", "signature_middle"])
def test_tampered_cookie_is_rejected(client, part):
    """Change one character in the signed payload, or in the middle of the signature.

    (Not the signature's last character: base64 ignores its 2 unused bits, so some replacements
    decode to the very same signature and are rightly accepted.)
    """
    login(client)
    token = client.cookies[COOKIE_NAME]
    index = 3 if part == "payload" else token.rfind(".") + 6
    client.cookies.clear()
    response = client.get("/api/auth/me", headers={"Cookie": f"{COOKIE_NAME}={_flip(token, index)}"})
    assert response.status_code == 401
    # sanity check of the test itself: the untouched token is accepted
    assert client.get("/api/auth/me", headers={"Cookie": f"{COOKIE_NAME}={token}"}).status_code == 200


def test_garbage_cookie_is_rejected(client):
    client.cookies.set(COOKIE_NAME, "bukan-token-yang-valid")
    assert client.get("/api/auth/me").status_code == 401


def test_cookie_signed_with_another_secret_is_rejected(client):
    forged = create_session_token(replace(get_settings(), secret_key="k" * 40))
    client.cookies.set(COOKIE_NAME, forged)
    assert client.get("/api/auth/me").status_code == 401


def test_expired_session_is_rejected(client, monkeypatch):
    login(client)
    assert client.get("/api/auth/me").status_code == 200
    monkeypatch.setattr(auth_module, "SESSION_MAX_AGE", -1)  # every token is now older than allowed
    assert client.get("/api/auth/me").status_code == 401


@pytest.mark.parametrize(
    "variable, value",
    [("SECRET_KEY", "k" * 40), ("ADMIN_USERNAME", "admin-baru"), ("ADMIN_PASSWORD_HASH", make_hash("password-baru"))],
    ids=["secret_key_changed", "username_changed", "password_changed"],
)
def test_changing_credentials_logs_out_existing_sessions(client, monkeypatch, variable, value):
    login(client)
    assert client.get("/api/auth/me").status_code == 200
    monkeypatch.setenv(variable, value)
    get_settings.cache_clear()
    assert client.get("/api/auth/me").status_code == 401


# ---- admin pages: redirect to login unless logged in ------------------------------------------

@pytest.mark.parametrize("path", ["/admin", "/admin/register", "/admin/rekap"])
def test_admin_pages_redirect_to_login_without_session(client, path):
    response = client.get(path, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/admin/login"


def test_login_page_is_public(client):
    response = client.get("/admin/login", follow_redirects=False)
    assert response.status_code == 200
    assert "Login Admin" in response.text
    assert response.headers["cache-control"] == "no-store"


def test_admin_page_opens_after_login_and_login_page_then_redirects(client):
    login(client)
    page = client.get("/admin", follow_redirects=False)
    assert page.status_code == 200
    assert "Dashboard Admin" in page.text
    assert page.headers["cache-control"] == "no-store"
    again = client.get("/admin/login", follow_redirects=False)
    assert again.status_code == 303 and again.headers["location"] == "/admin"


def test_admin_page_redirects_again_after_logout(client):
    login(client)
    client.post("/api/auth/logout")
    assert client.get("/admin", follow_redirects=False).status_code == 303


@pytest.mark.parametrize(
    "path",
    [
        "/admin/index.html",
        "/ADMIN/index.html",
        "/admin./index.html",
        "/admin/login.html",
        "/static/admin/index.html",
        "/css/../admin/index.html",
        "/js/%2e%2e/admin/index.html",
    ],
)
def test_admin_html_cannot_be_reached_as_a_static_file(client, path):
    """The admin folder must not be served statically, otherwise the login check could be bypassed."""
    response = client.get(path, follow_redirects=False)
    assert response.status_code in (303, 404)
    assert "Dashboard Admin" not in response.text and "Login Admin" not in response.text


def test_admin_html_is_not_static_even_when_logged_in(client):
    login(client)
    assert client.get("/admin/index.html", follow_redirects=False).status_code == 404


# ---- what stays public, and what is gone -------------------------------------------------------

@pytest.mark.parametrize("path", ["/", "/api/health", "/api/kiosk/today", "/css/app.css", "/js/kiosk.js"])
def test_kiosk_side_stays_public(client, path):
    assert client.get(path).status_code == 200


def test_recognize_stays_public(client):
    response = client.post("/api/recognize", files={"frame": ("f.jpg", b"x", "image/jpeg")})
    assert response.status_code == 200
    assert response.json()["status"] == "no_session"


def test_dev_open_session_endpoint_is_gone(client, monkeypatch):
    monkeypatch.setenv("DEV", "1")
    assert client.post("/api/dev/open-session").status_code == 404
    login(client)
    assert client.post("/api/dev/open-session").status_code == 404


# ---- startup warnings ---------------------------------------------------------------------------

def _settings(**overrides):
    base = replace(
        get_settings(), admin_password_hash=make_hash(PASSWORD), secret_key=SECRET, admin_username=USERNAME
    )
    return replace(base, **overrides)


def test_no_warning_for_good_config(client, caplog):
    with caplog.at_level(logging.WARNING, logger="app.auth"):
        warn_if_insecure(_settings())
    assert caplog.records == []


def test_warns_about_empty_hash_default_and_short_secret(client, caplog):
    with caplog.at_level(logging.WARNING, logger="app.auth"):
        warn_if_insecure(_settings(admin_password_hash=""))
        warn_if_insecure(_settings(secret_key=auth_module.DEFAULT_SECRET_KEY))
        warn_if_insecure(_settings(secret_key="pendek"))
    messages = " | ".join(r.getMessage() for r in caplog.records)
    assert "ADMIN_PASSWORD_HASH" in messages
    assert messages.count("SECRET_KEY") == 2
