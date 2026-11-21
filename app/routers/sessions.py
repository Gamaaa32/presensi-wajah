"""Sessions, attendance recap, export and the unknown-event log (PRD section 7 F3 and section 9).

Every endpoint here is admin-only (router-level require_admin dependency).
"""

import csv
import io
import re
import sqlite3
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from openpyxl import Workbook
from openpyxl.styles import Font
from pydantic import BaseModel, Field, field_validator

from app.auth import require_admin
from app.db import open_db

router = APIRouter(prefix="/api", tags=["sessions"], dependencies=[Depends(require_admin)])

EXPORT_COLUMNS = ["No", "Nama", "NIM", "Waktu tercatat", "Jarak", "Status"]  # same order as the recap table
CSV_MEDIA_TYPE = "text/csv; charset=utf-8"
XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_FOREVER = "9999-12-31 23:59:59"


# ---- helpers ----------------------------------------------------------------------------------

def _session_dict(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "started_at": row["started_at"],
        "ended_at": row["ended_at"],
        "is_open": bool(row["is_open"]),
    }


def _get_session(conn: sqlite3.Connection, session_id: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT id, name, started_at, ended_at, is_open FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="session_not_found")
    return row


def build_recap(conn: sqlite3.Connection, session: sqlite3.Row) -> dict:
    """Everyone who belongs to the session's roster, with their attendance (or "Tidak hadir").

    The roster is all registered people, except those registered after the session ended
    (they could not have attended, so they must not show up as absent in an old session).
    Rows keep registration order, like the kiosk list.
    """
    people = conn.execute(
        """
        SELECT p.id AS person_id, p.nim, p.name, a.timestamp, a.distance
        FROM persons p
        LEFT JOIN attendance a ON a.person_id = p.id AND a.session_id = ?
        WHERE a.id IS NOT NULL OR p.created_at <= ?
        ORDER BY p.id
        """,
        (session["id"], session["ended_at"] or _FOREVER),
    ).fetchall()
    unknown_events = conn.execute(
        "SELECT COUNT(*) FROM unknown_events WHERE session_id = ?", (session["id"],)
    ).fetchone()[0]

    rows = []
    for number, person in enumerate(people, start=1):
        present = person["timestamp"] is not None
        rows.append(
            {
                "no": number,
                "person_id": person["person_id"],
                "nim": person["nim"],
                "name": person["name"],
                "status": "Hadir" if present else "Tidak hadir",
                "present": present,
                "timestamp": person["timestamp"],
                "distance": person["distance"],
            }
        )
    present_count = sum(1 for r in rows if r["present"])
    return {
        "session": _session_dict(session),
        "summary": {
            "total": len(rows),
            "present": present_count,
            "absent": len(rows) - present_count,
            "unknown_events": unknown_events,
        },
        "rows": rows,
    }


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _safe_cell(text: str) -> str:
    """Neutralise spreadsheet formula injection: a cell starting with = + - @ would be executed by Excel."""
    return "'" + text if text.startswith(_FORMULA_PREFIXES) else text


def _filename(session: dict, extension: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", session["name"]).strip("-").lower()[:40] or "sesi"
    return f"rekap-{session['id']}-{slug}.{extension}"


def _export_rows(recap: dict) -> list[list]:
    return [
        [
            r["no"],
            _safe_cell(r["name"]),
            _safe_cell(r["nim"]),
            r["timestamp"] or "",
            round(r["distance"], 4) if r["distance"] is not None else "",
            r["status"],
        ]
        for r in recap["rows"]
    ]


def _build_csv(recap: dict) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(EXPORT_COLUMNS)
    for row in _export_rows(recap):
        writer.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in row])
    return buffer.getvalue().encode("utf-8-sig")  # BOM so Excel reads UTF-8 names correctly


def _build_xlsx(recap: dict) -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Rekap"
    sheet.append(EXPORT_COLUMNS)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for row in _export_rows(recap):
        sheet.append(row)
        if isinstance(row[4], float):
            sheet.cell(row=sheet.max_row, column=5).number_format = "0.0000"
    for column, width in zip("ABCDEF", (6, 36, 16, 21, 10, 12)):
        sheet.column_dimensions[column].width = width
    sheet.freeze_panes = "A2"

    session, summary = recap["session"], recap["summary"]
    info = workbook.create_sheet("Info")
    for line in (
        ("Sesi", _safe_cell(session["name"])),
        ("Dibuka", session["started_at"]),
        ("Ditutup", session["ended_at"] or "Masih dibuka"),
        ("Hadir", summary["present"]),
        ("Tidak hadir", summary["absent"]),
        ("Total anggota", summary["total"]),
        ("Kejadian unknown", summary["unknown_events"]),
    ):
        info.append(line)
    info.column_dimensions["A"].width = 20
    info.column_dimensions["B"].width = 36
    for cell in info["A"]:
        cell.font = Font(bold=True)

    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


# ---- sessions ---------------------------------------------------------------------------------

class SessionIn(BaseModel):
    name: str = Field(max_length=200)

    @field_validator("name")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name must not be blank")
        return value


@router.get("/sessions")
def list_sessions() -> list[dict]:
    """All sessions, newest first, with how many people attended and how many unknown events."""
    with open_db() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.name, s.started_at, s.ended_at, s.is_open,
                   (SELECT COUNT(*) FROM attendance a WHERE a.session_id = s.id) AS attendance_count,
                   (SELECT COUNT(*) FROM unknown_events u WHERE u.session_id = s.id) AS unknown_count
            FROM sessions s
            ORDER BY s.id DESC
            """
        ).fetchall()
    return [
        {**_session_dict(r), "attendance_count": r["attendance_count"], "unknown_count": r["unknown_count"]}
        for r in rows
    ]


@router.post("/sessions", status_code=201)
def create_session(body: SessionIn) -> dict:
    """Open a new session. Refused (409) while another session is still open."""
    with open_db() as conn:
        if conn.execute("SELECT 1 FROM sessions WHERE is_open = 1").fetchone():
            raise HTTPException(status_code=409, detail="session_already_open")
        try:
            with conn:
                cursor = conn.execute("INSERT INTO sessions (name) VALUES (?)", (body.name,))
        except sqlite3.IntegrityError:  # two requests raced; the unique index on open sessions caught it
            raise HTTPException(status_code=409, detail="session_already_open")
        return {**_session_dict(_get_session(conn, cursor.lastrowid)), "attendance_count": 0, "unknown_count": 0}


@router.post("/sessions/{session_id}/close")
def close_session(session_id: int) -> dict:
    with open_db() as conn:
        session = _get_session(conn, session_id)
        if not session["is_open"]:
            raise HTTPException(status_code=409, detail="session_already_closed")
        with conn:
            conn.execute(
                "UPDATE sessions SET is_open = 0, ended_at = datetime('now', 'localtime') WHERE id = ? AND is_open = 1",
                (session_id,),
            )
        return _session_dict(_get_session(conn, session_id))


# ---- recap and export -------------------------------------------------------------------------

@router.get("/sessions/{session_id}/attendance")
def session_attendance(session_id: int) -> dict:
    """Recap of one session: summary counts plus one row per member (absent members say "Tidak hadir")."""
    with open_db() as conn:
        return build_recap(conn, _get_session(conn, session_id))


@router.get("/sessions/{session_id}/export")
def export_session(session_id: int, file_format: Literal["csv", "xlsx"] = Query(alias="format")) -> Response:
    """Download the recap as CSV or XLSX (absent members included)."""
    with open_db() as conn:
        recap = build_recap(conn, _get_session(conn, session_id))
    if file_format == "csv":
        content, media_type = _build_csv(recap), CSV_MEDIA_TYPE
    else:
        content, media_type = _build_xlsx(recap), XLSX_MEDIA_TYPE
    headers = {"Content-Disposition": f'attachment; filename="{_filename(recap["session"], file_format)}"'}
    return Response(content=content, media_type=media_type, headers=headers)


@router.get("/attendance/summary")
def attendance_summary() -> list[dict]:
    """Per member: sessions attended / sessions they belonged to (the dashboard's bar chart).

    A session counts for a member under the same roster rule as the recap: attended it, or was
    registered before it ended (so a member added later is not "absent" from older sessions).
    """
    with open_db() as conn:
        rows = conn.execute(
            """
            SELECT p.id AS person_id, p.nim, p.name,
                   (SELECT COUNT(*) FROM attendance a WHERE a.person_id = p.id) AS attended,
                   (SELECT COUNT(*) FROM sessions s
                     WHERE p.created_at <= COALESCE(s.ended_at, ?)
                        OR EXISTS (SELECT 1 FROM attendance a2 WHERE a2.session_id = s.id AND a2.person_id = p.id)
                   ) AS total_sessions
            FROM persons p
            ORDER BY p.id
            """,
            (_FOREVER,),
        ).fetchall()
    return [
        {
            "person_id": r["person_id"],
            "nim": r["nim"],
            "name": r["name"],
            "attended": r["attended"],
            "total_sessions": r["total_sessions"],
        }
        for r in rows
    ]


# ---- unknown events ---------------------------------------------------------------------------

@router.get("/unknown-events")
def unknown_events(session_id: int | None = None, limit: int = Query(100, ge=1, le=500)) -> list[dict]:
    """Unknown-face events (time and nearest distance only, never a photo), newest first."""
    with open_db() as conn:
        sql = (
            "SELECT u.id, u.session_id, s.name AS session_name, u.timestamp, u.nearest_distance "
            "FROM unknown_events u JOIN sessions s ON s.id = u.session_id"
        )
        params: list = []
        if session_id is not None:
            _get_session(conn, session_id)  # 404 for an unknown session instead of a silent empty list
            sql += " WHERE u.session_id = ?"
            params.append(session_id)
        sql += " ORDER BY u.timestamp DESC, u.id DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()
    return [
        {
            "id": r["id"],
            "session_id": r["session_id"],
            "session_name": r["session_name"],
            "timestamp": r["timestamp"],
            "nearest_distance": r["nearest_distance"],
        }
        for r in rows
    ]
