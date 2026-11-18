"""POST /api/auth/login, POST /api/auth/logout, GET /api/auth/me (PRD sections 4 and 9)."""

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field

from app.auth import COOKIE_NAME, SESSION_MAX_AGE, create_session_token, require_admin, verify_credentials
from app.config import get_settings

router = APIRouter(prefix="/api/auth", tags=["auth"])

# Same flags on set and delete: HttpOnly hides the cookie from JavaScript, SameSite=Lax stops it being
# sent on cross-site POSTs. No Secure flag because the app runs on plain http://localhost.
_COOKIE_FLAGS = {"path": "/", "httponly": True, "samesite": "lax"}


class LoginIn(BaseModel):
    username: str = Field(max_length=100)
    password: str = Field(max_length=256)


@router.post("/login")
def login(body: LoginIn, response: Response) -> dict:
    settings = get_settings()
    if not verify_credentials(body.username, body.password, settings):
        raise HTTPException(status_code=401, detail="invalid_credentials")  # never says which part was wrong
    response.set_cookie(COOKIE_NAME, create_session_token(settings), max_age=SESSION_MAX_AGE, **_COOKIE_FLAGS)
    return {"username": settings.admin_username}


@router.post("/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(COOKIE_NAME, **_COOKIE_FLAGS)
    return {"ok": True}


@router.get("/me")
def me(username: str = Depends(require_admin)) -> dict:
    """Who is logged in (also the simplest endpoint to check that a session works)."""
    return {"username": username}
