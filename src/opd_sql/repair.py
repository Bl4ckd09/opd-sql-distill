"""2-turn execution result-preview verification and semantic SQL repair."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from opd_sql.verifier import _is_safe_select, parse_completion


def execute_preview(
    conn: sqlite3.Connection, completion: str, max_rows: int = 3
) -> tuple[bool, str]:
    """Execute a completion against a read-only SQLite connection without ground truth.

    Returns (executed_ok, preview_or_error_text).
    """
    parsed = parse_completion(completion)
    obj = parsed.obj
    if obj is None:
        return False, "Invalid JSON: response must be a single JSON object."

    tool = obj.get("tool")
    if tool == "unanswerable":
        reason = obj.get("reason")
        if isinstance(reason, str) and reason.strip():
            return True, f"Returned unanswerable (reason: {reason.strip()[:120]})."
        return False, "Invalid unanswerable response: missing non-empty reason."

    if tool != "run_sql":
        return False, f"Invalid tool '{tool}': expected 'run_sql' or 'unanswerable'."

    sql = obj.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        return False, "Missing non-empty 'sql' string."

    if not _is_safe_select(sql):
        return False, "Unsafe SQL: must be a single read-only SELECT or WITH query."

    try:
        cur = conn.execute(sql)
        cols = [d[0] for d in (cur.description or ())]
        rows = cur.fetchall()
    except sqlite3.Error as exc:
        return False, f"SQLite execution error: {exc}"

    preview = [tuple(str(c)[:60] if c is not None else None for c in r) for r in rows[:max_rows]]
    return (
        True,
        f"Query executed cleanly: {len(rows)} row(s), columns={cols}, first_rows={preview}",
    )


def build_repair_messages(
    base_messages: list[dict[str, str]],
    first_completion: str,
    executed_ok: bool,
    preview_text: str,
) -> list[dict[str, str]]:
    """Build turn-2 verification and repair prompt from execution feedback."""
    if not executed_ok:
        instruction = (
            f"Execution feedback: {preview_text}\n"
            "Fix the error using only tables and columns in the schema, "
            "or return unanswerable if the schema cannot answer the question. "
            "Reply with ONLY a single JSON object."
        )
    else:
        instruction = (
            f"Execution feedback: {preview_text}\n"
            "Check if this result matches the question: verify join paths, filters "
            "(avoid unasked filters or wrong status filters), numerator/denominator order "
            "(percentages should be 0-100), and whether the row count matches what was asked "
            "(for example a single count vs one row per group). "
            "If the query is already correct, return the same JSON object. "
            "Otherwise return the corrected JSON object. Reply with ONLY a single JSON object."
        )
    return [
        *base_messages,
        {"role": "assistant", "content": first_completion},
        {"role": "user", "content": instruction},
    ]


def extract_sqlite_schema_with_samples(
    db_path: str | Path, max_sample_vals: int = 3, max_cols_per_table: int = 25
) -> str:
    """Extract SQLite schema with up to `max_sample_vals` distinct sample values per column."""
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
            col_parts = []
            for c in cols[:max_cols_per_table]:
                col_name = c[1]
                col_type = c[2] or "TEXT"
                try:
                    vals = [
                        row[0]
                        for row in conn.execute(
                            f'SELECT DISTINCT "{col_name}" FROM "{tbl}" '
                            f'WHERE "{col_name}" IS NOT NULL LIMIT {max_sample_vals}'
                        ).fetchall()
                    ]
                except sqlite3.Error:
                    vals = []
                if vals:
                    val_str = ", ".join(repr(str(v)[:30]) for v in vals)
                    col_parts.append(f"{col_name} ({col_type}; e.g. {val_str})")
                else:
                    col_parts.append(f"{col_name} ({col_type})")
            if len(cols) > max_cols_per_table:
                col_parts.append(f"... +{len(cols) - max_cols_per_table} more cols")
            lines.append(f"- {tbl}({', '.join(col_parts)})")
            for fk in conn.execute(f'PRAGMA foreign_key_list("{tbl}")').fetchall():
                fk_lines.append(f"- {tbl}.{fk[3]} -> {fk[2]}.{fk[4]}")
        if fk_lines:
            lines.append("\nForeign keys:")
            lines.extend(fk_lines)
        return "\n".join(lines)
    finally:
        conn.close()


def summarize_repair(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize turn-1 vs turn-2 accuracy, fixes, regressions, and latency."""
    n = len(rows)
    if n == 0:
        raise ValueError("rows must be non-empty")
    t1 = sum(1 for r in rows if r["turn1"]["exact_match"])
    t2 = sum(1 for r in rows if r["turn2"]["exact_match"])
    err_only = sum(1 for r in rows if r["error_only_retry"]["exact_match"])
    fixed = sum(1 for r in rows if not r["turn1"]["exact_match"] and r["turn2"]["exact_match"])
    regressed = sum(1 for r in rows if r["turn1"]["exact_match"] and not r["turn2"]["exact_match"])
    fixed_err = sum(
        1 for r in rows if not r["turn1"]["exact_match"] and r["error_only_retry"]["exact_match"]
    )
    regressed_err = sum(
        1 for r in rows if r["turn1"]["exact_match"] and not r["error_only_retry"]["exact_match"]
    )
    t1_ms = round(sum(r["turn1"]["latency_ms"] for r in rows) / n, 1)
    t2_ms = round(sum(r["turn2"]["latency_ms"] for r in rows) / n, 1)
    return {
        "n_tasks": n,
        "turn1_exact": t1,
        "turn1_acc": round(t1 / n, 4),
        "error_only_exact": err_only,
        "error_only_fixed": fixed_err,
        "error_only_regressed": regressed_err,
        "turn2_exact": t2,
        "turn2_acc": round(t2 / n, 4),
        "fixed": fixed,
        "regressed": regressed,
        "net_delta": t2 - t1,
        "mean_turn1_ms": t1_ms,
        "mean_turn2_extra_ms": t2_ms,
    }
