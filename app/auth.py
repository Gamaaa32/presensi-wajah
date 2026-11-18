"""Admin authentication: bcrypt password check + signed session cookie (itsdangerous).

The cookie holds the username and a short fingerprint of the password hash, signed with SECRET_KEY.
It cannot be edited without invalidating the signature, expires after SESSION_MAX_AGE, and stops
working if SECRET_KEY, ADMIN_USERNAME or ADMIN_PASSWORD_HASH change. Logging out only clears the
cookie in the browser (a copied cookie would stay valid until it expires; fine for a local app).
"""

import hashlib
import logging
import secrets

import bcrypt
from fastapi import HTTPException, Request
from itsdangerous import BadSignature, URLSafeTimedSerializer

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

COOKIE_NAME = "presensi_session"
SESSION_MAX_AGE = 8 * 60 * 60  # seconds
_SALT = "presensi-admin-session"
DEFAULT_SECRET_KEY = "ganti-dengan-string-acak-panjang"


def _serializer(settings: Settings) -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(settings.secret_key, salt=_SALT)


def _hash_fingerprint(settings: Settings) -> str:
    return hashlib.sha256(settings.admin_password_hash.encode("utf-8")).hexdigest()[:16]


def verify_credentials(username: str, password: str, settings: Settings) -> bool:
    """True only if both the username and the password are right (the same answer for either mistake)."""
    password_ok = False
    if settings.admin_password_hash:
        try:
            password_ok = bcrypt.checkpw(password.encode("utf-8"), settings.admin_password_hash.encode("utf-8"))
        except ValueError:  # malformed hash in .env, or a password longer than bcrypt's 72-byte limit
            password_ok = False
    username_ok = secrets.compare_digest(username.encode("utf-8"), settings.admin_username.encode("utf-8"))
    return username_ok and password_ok  # both are always evaluated, so timing does not reveal which was wrong


def create_session_token(settings: Settings) -> str:
    return _serializer(settings).dumps({"u": settings.admin_username, "h": _hash_fingerprint(settings)})


def read_session_token(token: str, settings: Settings) -> str | None:
    """Return the username if the token is genuine, unexpired and still matches the current config."""
    try:
        data = _serializer(settings).loads(token, max_age=SESSION_MAX_AGE)
    except BadSignature:  # also covers SignatureExpired
        return None
    if not isinstance(data, dict):
        return None
    if data.get("u") != settings.admin_username or data.get("h") != _hash_fingerprint(settings):
        return None
    return data["u"]


def get_admin_user(request: Request) -> str | None:
    """The logged-in admin's username, or None."""
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    return read_session_token(token, get_settings())


def require_admin(request: Request) -> str:
    """FastAPI dependency for admin endpoints: 401 unless a valid session cookie is present."""
    username = get_admin_user(request)
    if username is None:
        raise HTTPException(status_code=401, detail="not_authenticated")
    return username


def warn_if_insecure(settings: Settings) -> None:
    """Log (at startup) configuration mistakes that would make the login useless or forgeable."""
    if not settings.admin_password_hash:
        logger.warning("ADMIN_PASSWORD_HASH is empty: nobody can log in. Run scripts/make_password_hash.py.")
    if settings.secret_key == DEFAULT_SECRET_KEY or len(settings.secret_key) < 32:
        logger.warning("SECRET_KEY is the default or too short: session cookies could be forged. Set a long random value in .env.")
