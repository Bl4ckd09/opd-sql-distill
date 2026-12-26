"""Deterministic JSON schema + SQLite execution verifier and shaped RLVR reward."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from opd_sql.dataset import Task

FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VerifyResult:
    reward: float
    exact_match: bool
    json_valid: bool
    sql_safe: bool
    sql_executed: bool
    predicted_tool: str | None
    error: str | None = None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model output (tolerating fenced code blocks)."""
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
        s = s.strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # Fallback: locate first balanced {...}
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _normalize_cell(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    if v is None:
        return None
    return str(v).strip()


def _normalize_rows(rows: list[tuple[Any, ...]], order_sensitive: bool) -> list[tuple[Any, ...]]:
    norm = [tuple(_normalize_cell(c) for c in r) for r in rows]
    if not order_sensitive:
        norm.sort(key=lambda r: tuple("" if c is None else str(c) for c in r))
    return norm


def _is_safe_select(sql: str) -> bool:
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        return False
    if ";" in stripped:
        return False
    if FORBIDDEN_SQL.search(stripped):
        return False
    low = stripped.lower()
    return low.startswith("select") or low.startswith("with")


def verify_completion(conn: sqlite3.Connection, task: Task, completion: str) -> VerifyResult:
    """Score a model completion in [0.0, 1.0] against the deterministic SQLite ground truth."""
    obj = extract_json_object(completion)
    if obj is None:
        return VerifyResult(0.0, False, False, False, False, None, "invalid_json")

    tool = obj.get("tool")
    if tool not in ("run_sql", "unanswerable"):
        return VerifyResult(0.1, False, False, False, False, str(tool), "invalid_tool")

    # Unanswerable tasks
    if task.expected_tool == "unanswerable":
        if tool == "unanswerable" and isinstance(obj.get("reason"), str) and obj["reason"].strip():
            return VerifyResult(1.0, True, True, True, True, "unanswerable")
        return VerifyResult(0.1, False, True, False, False, tool, "should_be_unanswerable")

    # Answerable tasks
    if tool != "run_sql":
        return VerifyResult(0.1, False, True, False, False, tool, "false_unanswerable")

    sql = obj.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        return VerifyResult(0.2, False, True, False, False, tool, "missing_sql")

    if not _is_safe_select(sql):
        return VerifyResult(0.2, False, True, False, False, tool, "unsafe_or_non_select_sql")

    try:
        pred_rows = conn.execute(sql).fetchall()
    except sqlite3.Error as exc:
        return VerifyResult(0.3, False, True, True, False, tool, f"sql_error: {exc}")

    assert task.reference_sql is not None
    ref_rows = conn.execute(task.reference_sql).fetchall()

    pred_norm = _normalize_rows(pred_rows, task.order_sensitive)
    ref_norm = _normalize_rows(ref_rows, task.order_sensitive)

    if pred_norm == ref_norm:
        return VerifyResult(1.0, True, True, True, True, tool)

    # Partial credit if same row count or non-empty valid execution
    return VerifyResult(0.4, False, True, True, True, tool, "result_mismatch")
