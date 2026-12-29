"""Unit tests for BIRD Mini-Dev SQLite evaluation harness."""

from __future__ import annotations

import json
import sqlite3

from opd_sql.bird_eval import (
    build_bird_messages,
    extract_sqlite_ddl,
    extract_sqlite_schema,
    score_bird_completion,
    stratified_bird_sample,
    summarize_bird_results,
)


def _make_sample_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE schools (id INTEGER PRIMARY KEY, name TEXT, county TEXT);
        CREATE TABLE scores (id INTEGER PRIMARY KEY, school_id INTEGER REFERENCES schools(id), avg_math REAL);
        INSERT INTO schools VALUES (1, 'Alpha', 'Alameda'), (2, 'Beta', 'Marin');
        INSERT INTO scores VALUES (1, 1, 512.5), (2, 2, 605.25);
        """
    )
    conn.commit()
    conn.close()


def test_extract_schema_and_score_bird(tmp_path):
    db_path = tmp_path / "schools.sqlite"
    _make_sample_db(db_path)

    schema = extract_sqlite_schema(db_path)
    assert "schools(id (INTEGER), name (TEXT), county (TEXT))" in schema
    assert "scores.school_id -> schools.id" in schema

    msgs = build_bird_messages("Highest math school?", "Use avg_math.", schema)
    assert len(msgs) == 2
    assert "Evidence: Use avg_math." in msgs[1]["content"]

    gold = "SELECT s.name FROM schools s JOIN scores sc ON s.id = sc.school_id ORDER BY sc.avg_math DESC LIMIT 1"
    good = json.dumps({"tool": "run_sql", "sql": gold})
    res_ok = score_bird_completion(db_path, gold, good)
    assert res_ok["exact_match"] and res_ok["json_valid"] and res_ok["sql_executed"]

    bad = json.dumps({"tool": "run_sql", "sql": "SELECT name FROM schools LIMIT 1"})
    res_bad = score_bird_completion(db_path, gold, bad)
    assert not res_bad["exact_match"] and res_bad["sql_executed"] and res_bad["error"] == "result_mismatch"

    err = json.dumps({"tool": "run_sql", "sql": "SELECT nonexistent FROM schools"})
    res_err = score_bird_completion(db_path, gold, err)
    assert not res_err["exact_match"] and not res_err["sql_executed"]


def test_stratified_sample_and_summary():
    rows = [
        {"question_id": i, "db_id": f"db_{i % 4}", "difficulty": ["simple", "moderate", "challenging"][i % 3]}
        for i in range(60)
    ]
    picked = stratified_bird_sample(rows, limit=12, seed=42)
    assert len(picked) == 12
    assert len({r["db_id"] for r in picked}) == 4
    assert len({r["difficulty"] for r in picked}) == 3

    scored = [
        {"db_id": "db_0", "difficulty": "simple", "exact_match": True, "json_valid": True, "sql_executed": True},
        {"db_id": "db_1", "difficulty": "moderate", "exact_match": False, "json_valid": True, "sql_executed": True},
    ]
    s = summarize_bird_results(scored)
    assert s["exact"] == 1 and s["ex_acc"] == 0.5
    assert s["by_difficulty"]["simple"] == {"n": 1, "exact": 1}


def test_extract_ddl_and_proportional_sampling(tmp_path):
    db_path = tmp_path / "schools.sqlite"
    _make_sample_db(db_path)
    ddl = extract_sqlite_ddl(db_path)
    assert "CREATE TABLE schools" in ddl
    assert "REFERENCES schools(id)" in ddl

    # 30 simple, 50 moderate, 20 challenging -> limit 20 should yield 6 / 10 / 4
    rows = (
        [{"question_id": i, "db_id": f"db_{i % 3}", "difficulty": "simple"} for i in range(30)]
        + [{"question_id": 100 + i, "db_id": f"db_{i % 3}", "difficulty": "moderate"} for i in range(50)]
        + [{"question_id": 200 + i, "db_id": f"db_{i % 3}", "difficulty": "challenging"} for i in range(20)]
    )
    picked = stratified_bird_sample(rows, limit=20, seed=42)
    counts = {d: sum(1 for r in picked if r["difficulty"] == d) for d in ("simple", "moderate", "challenging")}
    assert counts == {"simple": 6, "moderate": 10, "challenging": 4}
