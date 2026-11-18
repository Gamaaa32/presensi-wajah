"""Admin HTML pages (PRD section 9).

app/static/admin/ is deliberately NOT mounted as static files: every admin page is served from a route
that checks the login first, and sends visitors without a session to /admin/login. Only /admin/login
itself is public.
"""

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse

from app.auth import get_admin_user

ADMIN_DIR = Path(__file__).resolve().parent.parent / "static" / "admin"
NO_STORE = {"Cache-Control": "no-store"}  # so the Back button after logout cannot show a cached admin page

router = APIRouter(include_in_schema=False)


def _send(file_name: str) -> FileResponse:
    path = ADMIN_DIR / file_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Halaman belum tersedia")
    return FileResponse(path, headers=NO_STORE)


@router.get("/admin/login")
def login_page(request: Request):
    if get_admin_user(request) is not None:  # already logged in
        return RedirectResponse("/admin", status_code=303)
    return _send("login.html")


def _protected_page(file_name: str):
    """Build a route handler that redirects to the login page unless an admin session exists."""

    def handler(request: Request):
        if get_admin_user(request) is None:
            return RedirectResponse("/admin/login", status_code=303)
        return _send(file_name)

    return handler


# The login check runs before the file lookup, so a missing page never reveals anything to visitors.
router.add_api_route("/admin", _protected_page("index.html"), methods=["GET"])
router.add_api_route("/admin/register", _protected_page("register.html"), methods=["GET"])
router.add_api_route("/admin/rekap", _protected_page("rekap.html"), methods=["GET"])
