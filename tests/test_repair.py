"""Unit tests for 2-turn result-preview semantic SQL repair."""

from __future__ import annotations

import json
import sqlite3

from opd_sql.db import build_database
from opd_sql.repair import (
    build_repair_messages,
    execute_preview,
    extract_sqlite_schema_with_samples,
    summarize_repair,
)


def test_execute_preview_error_and_rows():
    conn = build_database(seed=42)
    try:
        ok, msg = execute_preview(conn, json.dumps({"tool": "run_sql", "sql": "SELECT bad_col FROM accounts"}))
        assert not ok and "no such column: bad_col" in msg

        ok, msg = execute_preview(conn, json.dumps({"tool": "run_sql", "sql": "SELECT COUNT(*) AS n FROM accounts"}))
        assert ok and "1 row(s)" in msg and "['n']" in msg

        ok, msg = execute_preview(conn, json.dumps({"tool": "unanswerable", "reason": "No NPS"}))
        assert ok and "unanswerable" in msg
    finally:
        conn.close()


def test_build_repair_messages_and_summary():
    base = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    m_err = build_repair_messages(base, '{"tool":"run_sql","sql":"SELECT x"}', False, "SQLite error")
    assert len(m_err) == 4 and "Fix the error" in m_err[3]["content"]

    m_ok = build_repair_messages(base, '{"tool":"run_sql","sql":"SELECT 1"}', True, "1 row(s)")
    assert len(m_ok) == 4 and "Check if this result matches" in m_ok[3]["content"]

    rows = [
        {
            "turn1": {"exact_match": False, "latency_ms": 500.0},
            "error_only_retry": {"exact_match": True},
            "turn2": {"exact_match": True, "latency_ms": 400.0},
        },
        {
            "turn1": {"exact_match": True, "latency_ms": 600.0},
            "error_only_retry": {"exact_match": True},
            "turn2": {"exact_match": False, "latency_ms": 450.0},
        },
    ]
    s = summarize_repair(rows)
    assert s["turn1_exact"] == 1 and s["turn2_exact"] == 1
    assert s["fixed"] == 1 and s["regressed"] == 1 and s["net_delta"] == 0
    assert s["error_only_exact"] == 2 and s["error_only_fixed"] == 1


def test_extract_sqlite_schema_with_samples(tmp_path):
    db_path = tmp_path / "mini.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        "CREATE TABLE items (id INTEGER, category TEXT);"
        "INSERT INTO items VALUES (1, 'Books'), (2, 'Music');"
    )
    conn.commit()
    conn.close()

    text = extract_sqlite_schema_with_samples(db_path, max_sample_vals=2)
    assert "items(" in text
    assert "'Books'" in text and "'Music'" in text
