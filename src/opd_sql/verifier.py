"""Deterministic JSON schema + SQLite execution verifier and shaped RLVR reward."""

from __future__ import annotations

import json
import math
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
        return v
    if v is None:
        return None
    return str(v).strip()


def _max_round_n(sql: str | None) -> int | None:
    """Largest literal N in ROUND(..., N); None if no such call."""
    if not sql:
        return None
    found: list[int] = []
    for m in re.finditer(r"\bROUND\s*\(", sql, flags=re.IGNORECASE):
        i, depth, start = m.end(), 1, m.end()
        while i < len(sql) and depth:
            if sql[i] == "(":
                depth += 1
            elif sql[i] == ")":
                depth -= 1
            i += 1
        if depth:
            continue
        inner, depth, comma = sql[start : i - 1], 0, -1
        for j, ch in enumerate(inner):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                comma = j
        if comma < 0:
            continue
        n_str = inner[comma + 1 :].strip()
        if re.fullmatch(r"-?\d+", n_str):
            found.append(int(n_str))
    return max(found) if found else None


def _cells_equal(pred: Any, ref: Any, round_n: int | None) -> bool:
    if pred is None or ref is None:
        return pred is None and ref is None
    pred_num = isinstance(pred, (int, float))
    ref_num = isinstance(ref, (int, float))
    if pred_num and ref_num:
        if isinstance(pred, int) and isinstance(ref, int):
            return pred == ref
        if math.isclose(pred, ref, rel_tol=1e-9, abs_tol=1e-9):
            return True
        if isinstance(ref, float) and round_n is not None:
            return abs(pred - ref) <= 0.5 * 10**-round_n + 1e-9
        return False
    if pred_num or ref_num:
        return False
    return pred == ref


def _rows_equal(pred: tuple[Any, ...], ref: tuple[Any, ...], round_n: int | None) -> bool:
    return len(pred) == len(ref) and all(
        _cells_equal(p, r, round_n) for p, r in zip(pred, ref)
    )


def _results_match(
    pred_rows: list[tuple[Any, ...]],
    ref_rows: list[tuple[Any, ...]],
    order_sensitive: bool,
    reference_sql: str | None,
) -> bool:
    if len(pred_rows) != len(ref_rows):
        return False
    pred = [tuple(_normalize_cell(c) for c in r) for r in pred_rows]
    ref = [tuple(_normalize_cell(c) for c in r) for r in ref_rows]
    round_n = _max_round_n(reference_sql)
    if order_sensitive:
        return all(_rows_equal(p, r, round_n) for p, r in zip(pred, ref))
    used = [False] * len(pred)
    for rrow in ref:
        for j, prow in enumerate(pred):
            if not used[j] and _rows_equal(prow, rrow, round_n):
                used[j] = True
                break
        else:
            return False
    return True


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
            return VerifyResult(1.0, True, True, True, False, "unanswerable")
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

    if _results_match(pred_rows, ref_rows, task.order_sensitive, task.reference_sql):
        return VerifyResult(1.0, True, True, True, True, tool)

    # Partial credit if same row count or non-empty valid execution
    return VerifyResult(0.4, False, True, True, True, tool, "result_mismatch")
