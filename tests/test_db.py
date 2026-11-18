import sqlite3

import pytest

from app.db import connect, init_db

EXPECTED_TABLES = {"persons", "face_embeddings", "sessions", "attendance", "unknown_events"}


@pytest.fixture
def conn(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    connection = connect(db_path)
    yield connection
    connection.close()


def _table_names(conn):
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {r["name"] for r in rows}


def _add_person(conn, nim="2501000001", name="Anggota Satu"):
    cur = conn.execute("INSERT INTO persons (name, nim) VALUES (?, ?)", (name, nim))
    conn.commit()
    return cur.lastrowid


def _add_session(conn, name="Sesi Uji", is_open=1):
    cur = conn.execute("INSERT INTO sessions (name, is_open) VALUES (?, ?)", (name, is_open))
    conn.commit()
    return cur.lastrowid


def test_all_five_tables_created(conn):
    assert EXPECTED_TABLES <= _table_names(conn)


def test_init_db_twice_is_safe(tmp_path):
    db_path = tmp_path / "twice.db"
    init_db(db_path)
    init_db(db_path)
    conn = connect(db_path)
    try:
        assert EXPECTED_TABLES <= _table_names(conn)
    finally:
        conn.close()


def test_init_db_creates_parent_folder(tmp_path):
    db_path = tmp_path / "nested" / "folder" / "test.db"
    init_db(db_path)
    assert db_path.exists()


def test_nim_must_be_unique(conn):
    _add_person(conn, nim="2501000001")
    with pytest.raises(sqlite3.IntegrityError):
        _add_person(conn, nim="2501000001", name="Orang Lain")


def test_attendance_unique_per_session_and_person(conn):
    person_id = _add_person(conn)
    session_id = _add_session(conn)
    conn.execute(
        "INSERT INTO attendance (session_id, person_id, distance) VALUES (?, ?, ?)",
        (session_id, person_id, 0.12),
    )
    conn.commit()
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO attendance (session_id, person_id, distance) VALUES (?, ?, ?)",
            (session_id, person_id, 0.10),
        )


def test_same_person_can_attend_different_sessions(conn):
    person_id = _add_person(conn)
    # only one session may be open at a time, so the first one is already closed
    s1, s2 = _add_session(conn, "Sesi 1", is_open=0), _add_session(conn, "Sesi 2")
    for sid in (s1, s2):
        conn.execute(
            "INSERT INTO attendance (session_id, person_id, distance) VALUES (?, ?, ?)",
            (sid, person_id, 0.2),
        )
    conn.commit()
    count = conn.execute("SELECT COUNT(*) AS n FROM attendance").fetchone()["n"]
    assert count == 2


def test_foreign_keys_are_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO face_embeddings (person_id, model_name, embedding) VALUES (?, ?, ?)",
            (9999, "Facenet512", b"\x00"),
        )


def test_deleting_person_deletes_embeddings(conn):
    person_id = _add_person(conn)
    conn.execute(
        "INSERT INTO face_embeddings (person_id, model_name, embedding) VALUES (?, ?, ?)",
        (person_id, "Facenet512", b"\x00\x01"),
    )
    conn.commit()
    conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))
    conn.commit()
    count = conn.execute("SELECT COUNT(*) AS n FROM face_embeddings").fetchone()["n"]
    assert count == 0
