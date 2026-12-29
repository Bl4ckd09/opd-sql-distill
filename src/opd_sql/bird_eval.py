"""BIRD Mini-Dev SQLite transfer evaluation harness (execution accuracy, EX)."""

from __future__ import annotations

import math
import random
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

from opd_sql.verifier import _is_safe_select, parse_completion


def extract_sqlite_schema(db_path: str | Path) -> str:
    """Extract a compact SQLite schema summary (tables, columns, foreign keys)."""
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        lines = ["Database schema (SQLite):"]
        fk_lines: list[str] = []
        for tbl in tables:
            cols = conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()
            col_strs = [f"{c[1]} ({c[2] or 'TEXT'})" for c in cols]
            lines.append(f"- {tbl}({', '.join(col_strs)})")
            for fk in conn.execute(f'PRAGMA foreign_key_list("{tbl}")').fetchall():
                fk_lines.append(f"- {tbl}.{fk[3]} -> {fk[2]}.{fk[4]}")
        if fk_lines:
            lines.append("\nForeign keys:")
            lines.extend(fk_lines)
        return "\n".join(lines)
    finally:
        conn.close()


def extract_sqlite_ddl(db_path: str | Path) -> str:
    """Extract official CREATE TABLE DDL statements (preserving PKs, FKs, and quoted identifiers)."""
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
        return "Database schema (SQLite DDL):\n\n" + "\n\n".join(r[0].strip() for r in rows)
    finally:
        conn.close()


def build_bird_messages(
    question: str, evidence: str, schema_text: str
) -> list[dict[str, str]]:
    """Build chat messages in the same single-JSON format used across opd-sql-distill."""
    sys_prompt = (
        "You are an enterprise analytics SQL assistant.\n"
        "Given a question, optional domain evidence, and the SQLite schema below, "
        "reply with ONLY a single JSON object and no extra text:\n"
        '{"tool": "run_sql", "sql": "<valid read-only SQLite SELECT query>"}\n\n'
        + schema_text
    )
    user_content = question.strip()
    if evidence and evidence.strip():
        user_content += f"\n\nEvidence: {evidence.strip()}"
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]


def stratified_bird_sample(
    rows: list[dict[str, Any]], limit: int = 100, seed: int = 42
) -> list[dict[str, Any]]:
    """Deterministically sample `limit` BIRD tasks proportional to true difficulty mix, balanced by db_id."""
    if len(rows) <= limit:
        return list(rows)
    rng = random.Random(seed)
    by_diff: dict[str, dict[str, list[dict[str, Any]]]] = {}
    diff_totals: Counter[str] = Counter()
    for row in rows:
        diff = str(row.get("difficulty", "unknown"))
        db_id = str(row["db_id"])
        by_diff.setdefault(diff, {}).setdefault(db_id, []).append(row)
        diff_totals[diff] += 1

    for db_map in by_diff.values():
        for bucket in db_map.values():
            rng.shuffle(bucket)

    # Allocate quotas proportional to true difficulty distribution
    total = sum(diff_totals.values())
    diffs = sorted(diff_totals.keys())
    quotas = {d: int(round(limit * diff_totals[d] / total)) for d in diffs}
    while sum(quotas.values()) > limit:
        largest = max(diffs, key=lambda d: quotas[d])
        quotas[largest] -= 1
    while sum(quotas.values()) < limit:
        largest = max(diffs, key=lambda d: diff_totals[d] - quotas[d])
        quotas[largest] += 1

    selected: list[dict[str, Any]] = []
    for diff in diffs:
        target = quotas[diff]
        db_map = by_diff[diff]
        db_ids = sorted(db_map.keys())
        taken = 0
        idx = 0
        while taken < target:
            progressed = False
            for db_id in db_ids:
                if taken >= target:
                    break
                if idx < len(db_map[db_id]):
                    selected.append(db_map[db_id][idx])
                    taken += 1
                    progressed = True
            if not progressed:
                break
            idx += 1
    return selected


def _normalize_cell(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return str(v)
        return round(v, 4)
    if isinstance(v, int) or v is None:
        return v
    return str(v).strip()


def _normalize_result(rows: list[tuple[Any, ...]]) -> Counter:
    return Counter(tuple(_normalize_cell(c) for c in r) for r in rows)


def execute_sql_with_timeout(
    db_path: str | Path, sql: str, timeout_s: float = 5.0
) -> tuple[bool, list[tuple[Any, ...]] | None, str | None]:
    """Execute a read-only SQLite query with a wall-clock progress-handler timeout."""
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    deadline = time.perf_counter() + timeout_s
    timed_out = False

    def _progress() -> int:
        nonlocal timed_out
        if time.perf_counter() > deadline:
            timed_out = True
            return 1
        return 0

    conn.set_progress_handler(_progress, 10_000)
    try:
        rows = conn.execute(sql).fetchall()
        return True, rows, None
    except sqlite3.OperationalError as exc:
        if timed_out or "interrupted" in str(exc).lower():
            return False, None, f"timeout>{timeout_s}s"
        return False, None, f"sql_error: {exc}"
    except sqlite3.Error as exc:
        return False, None, f"sql_error: {exc}"
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()


def score_bird_completion(
    db_path: str | Path, gold_sql: str, completion: str, timeout_s: float = 5.0
) -> dict[str, Any]:
    """Score one completion against BIRD gold SQL using standard execution match (EX)."""
    parsed = parse_completion(completion)
    obj = parsed.obj
    if obj is None:
        return {
            "exact_match": False,
            "json_valid": False,
            "sql_executed": False,
            "error": "invalid_json",
        }

    sql = obj.get("sql")
    if obj.get("tool") != "run_sql" or not isinstance(sql, str) or not sql.strip():
        return {
            "exact_match": False,
            "json_valid": parsed.valid,
            "sql_executed": False,
            "error": "missing_or_wrong_tool",
        }

    if not _is_safe_select(sql):
        return {
            "exact_match": False,
            "json_valid": parsed.valid,
            "sql_executed": False,
            "error": "unsafe_sql",
        }

    ok_pred, pred_rows, err_pred = execute_sql_with_timeout(db_path, sql, timeout_s=timeout_s)
    if not ok_pred or pred_rows is None:
        return {
            "exact_match": False,
            "json_valid": parsed.valid,
            "sql_executed": False,
            "error": err_pred,
        }

    ok_gold, gold_rows, err_gold = execute_sql_with_timeout(db_path, gold_sql, timeout_s=max(timeout_s, 15.0))
    if not ok_gold or gold_rows is None:
        return {
            "exact_match": False,
            "json_valid": parsed.valid,
            "sql_executed": True,
            "error": f"gold_error: {err_gold}",
        }

    # Official BIRD EX comparator: raw row set equality (set(pred_rows) == set(gold_rows))
    exact = set(pred_rows) == set(gold_rows)
    return {
        "exact_match": exact,
        "json_valid": parsed.valid,
        "sql_executed": True,
        "error": None if exact else "result_mismatch",
    }


def summarize_bird_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize BIRD execution accuracy overall, by difficulty, and by db_id."""
    n = len(rows)
    if n == 0:
        raise ValueError("rows must be non-empty")
    exact = sum(1 for r in rows if r["exact_match"])
    strict_json = sum(1 for r in rows if r["json_valid"])
    executed = sum(1 for r in rows if r["sql_executed"])

    by_diff: dict[str, dict[str, int]] = {}
    by_db: dict[str, dict[str, int]] = {}
    for r in rows:
        for bucket, key in ((by_diff, r.get("difficulty", "unknown")), (by_db, r["db_id"])):
            entry = bucket.setdefault(key, {"n": 0, "exact": 0})
            entry["n"] += 1
            entry["exact"] += int(bool(r["exact_match"]))

    return {
        "n_tasks": n,
        "exact": exact,
        "ex_acc": round(exact / n, 4),
        "strict_json_rate": round(strict_json / n, 4),
        "sql_executed_rate": round(executed / n, 4),
        "by_difficulty": by_diff,
        "by_db": by_db,
    }
