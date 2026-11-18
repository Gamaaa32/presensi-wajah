"""Sessions, attendance recap, CSV/XLSX export and the unknown-event log (all admin-only)."""

import csv
import io
import sqlite3

import pytest
from openpyxl import load_workbook

from app.db import connect, init_db

CSV_HEADER = ["No", "Nama", "NIM", "Waktu tercatat", "Jarak", "Status"]


# ---- helpers ----------------------------------------------------------------------------------

def run(db_path, sql, *params):
    conn = connect(db_path)
    try:
        with conn:
            cursor = conn.execute(sql, params)
        return cursor.lastrowid
    finally:
        conn.close()


def rows(db_path, sql, *params):
    conn = connect(db_path)
    try:
        return [tuple(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def add_person(db_path, person_id, nim, name, created_at="2026-11-01 08:00:00"):
    run(db_path, "INSERT INTO persons (id, nim, name, created_at) VALUES (?, ?, ?, ?)", person_id, nim, name, created_at)


def add_session(db_path, name="Sesi 1", started="2026-11-18 09:00:00", ended=None):
    return run(
        db_path,
        "INSERT INTO sessions (name, started_at, ended_at, is_open) VALUES (?, ?, ?, ?)",
        name, started, ended, 0 if ended else 1,
    )


def add_attendance(db_path, session_id, person_id, timestamp, distance):
    run(db_path, "INSERT INTO attendance (session_id, person_id, timestamp, distance) VALUES (?, ?, ?, ?)",
        session_id, person_id, timestamp, distance)


def add_unknown(db_path, session_id, timestamp, distance):
    run(db_path, "INSERT INTO unknown_events (session_id, timestamp, nearest_distance) VALUES (?, ?, ?)",
        session_id, timestamp, distance)


@pytest.fixture
def seeded(admin_client, db_path):
    """Four members; a closed session where two of them attended; one unknown event."""
    init_db(db_path)
    add_person(db_path, 1, "2902625921", "Efraim Marvel Oentoro")
    add_person(db_path, 2, "2902565512", "Christofer Djuhartono")
    add_person(db_path, 3, "2902648553", "Nyoman Duta Gama Trinugraha Giri")
    add_person(db_path, 4, "2902635613", "Muhammad Fariel Mugeni")
    session_id = add_session(db_path, "Kecerdasan Buatan - Pertemuan 7", ended="2026-11-18 10:58:00")
    add_attendance(db_path, session_id, 1, "2026-11-18 09:17:05", 0.123456)
    add_attendance(db_path, session_id, 3, "2026-11-18 09:24:10", 0.2)
    add_unknown(db_path, session_id, "2026-11-18 09:21:00", 0.4567)
    return session_id


# ---- every endpoint needs an admin session ----------------------------------------------------

@pytest.mark.parametrize(
    "method, path",
    [
        ("get", "/api/sessions"),
        ("post", "/api/sessions"),
        ("post", "/api/sessions/1/close"),
        ("get", "/api/sessions/1/attendance"),
        ("get", "/api/sessions/1/export?format=csv"),
        ("get", "/api/sessions/1/export?format=xlsx"),
        ("get", "/api/unknown-events"),
    ],
)
def test_endpoints_require_login(start_app, admin_env, method, path):
    client = start_app()
    kwargs = {"json": {"name": "x"}} if method == "post" and path == "/api/sessions" else {}
    response = getattr(client, method)(path, **kwargs)
    assert response.status_code == 401
    assert response.json() == {"detail": "not_authenticated"}


# ---- creating, listing and closing sessions ---------------------------------------------------

def test_create_session(admin_client):
    response = admin_client.post("/api/sessions", json={"name": "  Kecerdasan Buatan - Pertemuan 7  "})
    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "Kecerdasan Buatan - Pertemuan 7"  # trimmed
    assert body["is_open"] is True and body["ended_at"] is None and body["started_at"]
    assert (body["attendance_count"], body["unknown_count"]) == (0, 0)
    assert admin_client.get("/api/sessions").json()[0]["id"] == body["id"]


@pytest.mark.parametrize("payload", [{}, {"name": ""}, {"name": "   "}, {"name": "x" * 201}])
def test_invalid_session_names_are_422(admin_client, payload):
    assert admin_client.post("/api/sessions", json=payload).status_code == 422


def test_second_session_is_rejected_while_one_is_open(admin_client, db_path):
    first = admin_client.post("/api/sessions", json={"name": "Sesi 1"})
    second = admin_client.post("/api/sessions", json={"name": "Sesi 2"})

    assert first.status_code == 201
    assert second.status_code == 409
    assert second.json() == {"detail": "session_already_open"}
    assert rows(db_path, "SELECT COUNT(*) FROM sessions") == [(1,)]


def test_new_session_is_allowed_after_closing_the_previous_one(admin_client):
    first = admin_client.post("/api/sessions", json={"name": "Sesi 1"}).json()
    assert admin_client.post(f"/api/sessions/{first['id']}/close").status_code == 200
    second = admin_client.post("/api/sessions", json={"name": "Sesi 2"})
    assert second.status_code == 201
    assert [s["is_open"] for s in admin_client.get("/api/sessions").json()] == [True, False]  # newest first


def test_database_itself_refuses_a_second_open_session(admin_client, db_path):
    """The unique index is the safety net for two requests racing past the 'already open?' check."""
    add_session(db_path, "Sesi 1")
    with pytest.raises(sqlite3.IntegrityError):
        add_session(db_path, "Sesi 2")


def test_close_session(admin_client):
    created = admin_client.post("/api/sessions", json={"name": "Sesi 1"}).json()
    response = admin_client.post(f"/api/sessions/{created['id']}/close")
    assert response.status_code == 200
    body = response.json()
    assert body["is_open"] is False and body["ended_at"]


def test_closing_twice_or_unknown_session(admin_client):
    created = admin_client.post("/api/sessions", json={"name": "Sesi 1"}).json()
    admin_client.post(f"/api/sessions/{created['id']}/close")
    again = admin_client.post(f"/api/sessions/{created['id']}/close")
    assert again.status_code == 409 and again.json() == {"detail": "session_already_closed"}
    assert admin_client.post("/api/sessions/999/close").status_code == 404


def test_closed_session_stops_the_kiosk(admin_client):
    created = admin_client.post("/api/sessions", json={"name": "Sesi 1"}).json()
    frame = {"frame": ("f.jpg", b"x", "image/jpeg")}
    assert admin_client.post("/api/recognize", files=frame).json()["status"] == "no_face"
    admin_client.post(f"/api/sessions/{created['id']}/close")
    assert admin_client.post("/api/recognize", files=frame).json()["status"] == "no_session"


def test_list_sessions_has_counts_and_newest_first(admin_client, db_path, seeded):
    newer = add_session(db_path, "Sesi baru")
    body = admin_client.get("/api/sessions").json()
    assert [s["id"] for s in body] == [newer, seeded]
    assert (body[1]["attendance_count"], body[1]["unknown_count"]) == (2, 1)
    assert (body[0]["attendance_count"], body[0]["unknown_count"]) == (0, 0)


# ---- attendance recap -------------------------------------------------------------------------

def test_recap_lists_absent_members_as_tidak_hadir(admin_client, seeded):
    body = admin_client.get(f"/api/sessions/{seeded}/attendance").json()

    assert body["summary"] == {"total": 4, "present": 2, "absent": 2, "unknown_events": 1}
    assert body["session"]["name"] == "Kecerdasan Buatan - Pertemuan 7" and body["session"]["is_open"] is False
    by_name = {r["name"]: r for r in body["rows"]}
    assert [r["no"] for r in body["rows"]] == [1, 2, 3, 4]
    assert [r["name"] for r in body["rows"]] == [  # registration order, like the kiosk
        "Efraim Marvel Oentoro", "Christofer Djuhartono", "Nyoman Duta Gama Trinugraha Giri", "Muhammad Fariel Mugeni",
    ]
    efraim = by_name["Efraim Marvel Oentoro"]
    assert (efraim["status"], efraim["present"], efraim["timestamp"]) == ("Hadir", True, "2026-11-18 09:17:05")
    assert efraim["distance"] == pytest.approx(0.123456) and efraim["nim"] == "2902625921"
    absent = by_name["Christofer Djuhartono"]
    assert (absent["status"], absent["present"], absent["timestamp"], absent["distance"]) == ("Tidak hadir", False, None, None)


def test_recap_of_session_without_attendance_shows_everyone_absent(admin_client, db_path, seeded):
    empty = add_session(db_path, "Sesi kosong", started="2026-11-19 09:00:00")
    body = admin_client.get(f"/api/sessions/{empty}/attendance").json()
    assert body["summary"] == {"total": 4, "present": 0, "absent": 4, "unknown_events": 0}


def test_member_registered_after_a_session_ended_is_not_listed_as_absent(admin_client, db_path, seeded):
    add_person(db_path, 5, "2902000005", "Anggota Baru", created_at="2026-11-20 08:00:00")  # after the 10:58 close

    old = admin_client.get(f"/api/sessions/{seeded}/attendance").json()
    assert old["summary"]["total"] == 4 and "Anggota Baru" not in [r["name"] for r in old["rows"]]

    new_session = add_session(db_path, "Sesi baru", started="2026-11-21 09:00:00")
    assert admin_client.get(f"/api/sessions/{new_session}/attendance").json()["summary"]["total"] == 5


def test_member_registered_during_an_open_session_counts(admin_client, db_path):
    session_id = add_session(db_path, "Sesi terbuka")
    add_person(db_path, 1, "2902625921", "Efraim Marvel Oentoro", created_at="2099-01-01 00:00:00")
    # an open session has no end yet, so everybody registered so far belongs to its roster
    assert admin_client.get(f"/api/sessions/{session_id}/attendance").json()["summary"]["total"] == 1


def test_recap_of_unknown_session_is_404(admin_client):
    assert admin_client.get("/api/sessions/999/attendance").status_code == 404


# ---- CSV export -------------------------------------------------------------------------------

def _csv_rows(response):
    assert response.content.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM so Excel shows names correctly
    return list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))


def test_csv_export_content(admin_client, seeded):
    response = admin_client.get(f"/api/sessions/{seeded}/export?format=csv")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    disposition = response.headers["content-disposition"]
    assert disposition == f'attachment; filename="rekap-{seeded}-kecerdasan-buatan-pertemuan-7.csv"'
    assert _csv_rows(response) == [
        CSV_HEADER,
        ["1", "Efraim Marvel Oentoro", "2902625921", "2026-11-18 09:17:05", "0.1235", "Hadir"],
        ["2", "Christofer Djuhartono", "2902565512", "", "", "Tidak hadir"],
        ["3", "Nyoman Duta Gama Trinugraha Giri", "2902648553", "2026-11-18 09:24:10", "0.2000", "Hadir"],
        ["4", "Muhammad Fariel Mugeni", "2902635613", "", "", "Tidak hadir"],
    ]


def test_csv_preserves_non_ascii_names_commas_and_quotes(admin_client, db_path):
    add_person(db_path, 1, "0012345", 'Siti "Aisyah", Ñandú ü')
    session_id = add_session(db_path, "Sesi", ended="2026-11-18 11:00:00")
    assert _csv_rows(admin_client.get(f"/api/sessions/{session_id}/export?format=csv"))[1][1:3] == [
        'Siti "Aisyah", Ñandú ü', "0012345",  # leading zero of the NIM survives
    ]


# ---- XLSX export ------------------------------------------------------------------------------

def _workbook(response):
    return load_workbook(io.BytesIO(response.content))


def test_xlsx_export_content(admin_client, seeded):
    response = admin_client.get(f"/api/sessions/{seeded}/export?format=xlsx")

    assert response.status_code == 200
    assert response.headers["content-type"] == (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert response.headers["content-disposition"].endswith('.xlsx"')
    workbook = _workbook(response)
    assert workbook.sheetnames == ["Rekap", "Info"]
    table = [list(r) for r in workbook["Rekap"].iter_rows(values_only=True)]
    assert table == [
        CSV_HEADER,
        [1, "Efraim Marvel Oentoro", "2902625921", "2026-11-18 09:17:05", 0.1235, "Hadir"],
        [2, "Christofer Djuhartono", "2902565512", None, None, "Tidak hadir"],
        [3, "Nyoman Duta Gama Trinugraha Giri", "2902648553", "2026-11-18 09:24:10", 0.2, "Hadir"],
        [4, "Muhammad Fariel Mugeni", "2902635613", None, None, "Tidak hadir"],
    ]
    info = {r[0]: r[1] for r in workbook["Info"].iter_rows(values_only=True)}
    assert info == {
        "Sesi": "Kecerdasan Buatan - Pertemuan 7", "Dibuka": "2026-11-18 09:00:00", "Ditutup": "2026-11-18 10:58:00",
        "Hadir": 2, "Tidak hadir": 2, "Total anggota": 4, "Kejadian unknown": 1,
    }


def test_xlsx_of_open_session_says_masih_dibuka(admin_client, db_path):
    session_id = add_session(db_path, "Sesi terbuka")
    info = {r[0]: r[1] for r in _workbook(admin_client.get(f"/api/sessions/{session_id}/export?format=xlsx"))["Info"].iter_rows(values_only=True)}
    assert info["Ditutup"] == "Masih dibuka"


# ---- export safety and errors -----------------------------------------------------------------

@pytest.mark.parametrize("name", ["=HYPERLINK(\"http://evil\",\"x\")", "+1+1", "-2+3", "@SUM(A1)"])
def test_formula_injection_is_neutralised_in_csv_and_xlsx(admin_client, db_path, name):
    add_person(db_path, 1, "2902625921", name)
    session_id = add_session(db_path, "Sesi", ended="2026-11-18 11:00:00")

    csv_name = _csv_rows(admin_client.get(f"/api/sessions/{session_id}/export?format=csv"))[1][1]
    cell = _workbook(admin_client.get(f"/api/sessions/{session_id}/export?format=xlsx"))["Rekap"]["B2"]

    assert csv_name == "'" + name
    assert cell.value == "'" + name and cell.data_type == "s"  # a plain string, not a formula ("f")


def test_hostile_session_name_cannot_break_the_filename_header(admin_client, db_path):
    session_id = add_session(db_path, 'Bad"\r\nX-Evil: 1 ../../etc', ended="2026-11-18 11:00:00")
    response = admin_client.get(f"/api/sessions/{session_id}/export?format=csv")
    disposition = response.headers["content-disposition"]
    assert disposition == f'attachment; filename="rekap-{session_id}-bad-x-evil-1-etc.csv"'
    assert "x-evil" not in response.headers


def test_symbols_only_session_name_gets_a_fallback_filename(admin_client, db_path):
    session_id = add_session(db_path, "!!!", ended="2026-11-18 11:00:00")
    disposition = admin_client.get(f"/api/sessions/{session_id}/export?format=csv").headers["content-disposition"]
    assert disposition == f'attachment; filename="rekap-{session_id}-sesi.csv"'


@pytest.mark.parametrize("query", ["", "?format=pdf", "?format=CSV", "?format="])
def test_export_needs_a_valid_format(admin_client, seeded, query):
    assert admin_client.get(f"/api/sessions/{seeded}/export{query}").status_code == 422


def test_export_of_unknown_session_is_404(admin_client):
    assert admin_client.get("/api/sessions/999/export?format=csv").status_code == 404


# ---- unknown events ---------------------------------------------------------------------------

def test_unknown_events_filter_order_and_fields(admin_client, db_path, seeded):
    other = add_session(db_path, "Sesi lain", started="2026-11-19 09:00:00")
    add_unknown(db_path, seeded, "2026-11-18 09:50:00", 0.31)
    add_unknown(db_path, other, "2026-11-19 09:05:00", 0.55)

    one = admin_client.get(f"/api/unknown-events?session_id={seeded}").json()
    assert [e["timestamp"] for e in one] == ["2026-11-18 09:50:00", "2026-11-18 09:21:00"]  # newest first
    assert one[1] == {
        "id": one[1]["id"], "session_id": seeded, "session_name": "Kecerdasan Buatan - Pertemuan 7",
        "timestamp": "2026-11-18 09:21:00", "nearest_distance": 0.4567,
    }

    everything = admin_client.get("/api/unknown-events").json()
    assert [e["session_id"] for e in everything] == [other, seeded, seeded]


def test_unknown_events_have_no_photo_fields(admin_client, seeded):
    event = admin_client.get("/api/unknown-events").json()[0]
    assert set(event) == {"id", "session_id", "session_name", "timestamp", "nearest_distance"}


def test_unknown_events_limit_and_errors(admin_client, db_path, seeded):
    for minute in range(10, 15):
        add_unknown(db_path, seeded, f"2026-11-18 10:{minute}:00", 0.4)
    assert len(admin_client.get("/api/unknown-events?limit=3").json()) == 3
    assert admin_client.get("/api/unknown-events?limit=0").status_code == 422
    assert admin_client.get("/api/unknown-events?limit=501").status_code == 422
    assert admin_client.get("/api/unknown-events?session_id=999").status_code == 404
    assert admin_client.get("/api/unknown-events?session_id=abc").status_code == 422


def test_empty_unknown_log_is_an_empty_list(admin_client):
    assert admin_client.get("/api/unknown-events").json() == []
