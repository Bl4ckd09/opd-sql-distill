"""Schema-grounding, 1-turn execution retry, and pass@k / majority-vote probe."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from typing import Any

from opd_sql.db import SCHEMA_PROMPT
from opd_sql.ood_db import OOD_SCHEMA_PROMPT
from opd_sql.verifier import _is_safe_select, parse_completion

SAAS_GROUNDED_SYSTEM_PROMPT = (
    "You are an enterprise analytics SQL assistant.\n"
    "The database contains historical SaaS records through 2026-12 (including billing_month and event_month from 2026-07 to 2026-12).\n"
    "Given a business question and the SQLite schema below, reply with ONLY a single JSON object and no extra text.\n"
    "If the question can be answered from the schema, return:\n"
    '{"tool": "run_sql", "sql": "<valid read-only SQLite SELECT query>"}\n'
    "If the question asks for a column, metric, or link that does not exist in the schema (for example NPS score, employee salary, gross margin, or email address), return:\n"
    '{"tool": "unanswerable", "reason": "<short reason>"}\n\n'
    + SCHEMA_PROMPT
    + "\nForeign keys:\n"
    "- accounts.plan_id -> plans.plan_id\n"
    "- invoices.account_id -> accounts.account_id\n"
    "- support_tickets.account_id -> accounts.account_id\n"
    "- usage_events.account_id -> accounts.account_id\n\n"
    "Rules:\n"
    "1. Verify every table and column against the schema above. Use exact columns (for example accounts.industry, not company_name; plans.monthly_price_usd, not accounts.monthly_price_usd; accounts.region, not support_tickets.region).\n"
    "2. Do not add unasked filters (for example do not add status = 'active' unless the question asks for active accounts, and do not add error_count > 0 when computing error rates).\n"
    "3. If a requested metric or column is missing from the schema, return tool='unanswerable' instead of guessing.\n"
)

HEALTH_GROUNDED_SYSTEM_PROMPT = (
    "You are an enterprise analytics SQL assistant.\n"
    "The database contains historical clinical operations records through 2026-12 (visit_date from 2026-01-01 to 2026-12-31).\n"
    "Given a business question and the SQLite schema below, reply with ONLY a single JSON object and no extra text.\n"
    "If the question can be answered from the schema, return:\n"
    '{"tool": "run_sql", "sql": "<valid read-only SQLite SELECT query>"}\n'
    "If the question asks for a column, metric, or entity link that does not exist in the schema (for example patient_id, readmission linkage, diagnosis code, or clinician salary), return:\n"
    '{"tool": "unanswerable", "reason": "<short reason>"}\n\n'
    + OOD_SCHEMA_PROMPT
    + "\nForeign keys:\n"
    "- clinicians.hospital_id -> hospitals.hospital_id\n"
    "- visits.hospital_id -> hospitals.hospital_id\n"
    "- visits.clinician_id -> clinicians.clinician_id\n"
    "- claims.visit_id -> visits.visit_id\n\n"
    "Rules:\n"
    "1. Verify every table and column against the schema above. Use exact columns (for example claims.billed_usd and claims.approved_usd, not claimed_usd).\n"
    "2. Do not add unasked filters.\n"
    "3. If a requested metric, column, or entity link is missing from the schema, return tool='unanswerable' instead of guessing.\n"
)


def build_messages(task: Any, suite: str, prompt_style: str) -> list[dict[str, str]]:
    """Return chat messages for either the current or grounded prompt."""
    if prompt_style == "current":
        return task.to_messages()
    if prompt_style == "grounded":
        sys_prompt = (
            HEALTH_GROUNDED_SYSTEM_PROMPT if suite == "health" else SAAS_GROUNDED_SYSTEM_PROMPT
        )
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task.question},
        ]
    raise ValueError(f"Unknown prompt_style: {prompt_style}")


def _canonical_cell(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, int) or v is None:
        return v
    return str(v).strip()


def _canonical_rows(rows: list[tuple[Any, ...]]) -> tuple[tuple[Any, ...], ...]:
    norm = [tuple(_canonical_cell(c) for c in r) for r in rows]
    norm.sort(key=lambda r: tuple((c is None, str(type(c).__name__), str(c)) for c in r))
    return tuple(norm)


def check_executable(
    conn: sqlite3.Connection, completion: str
) -> tuple[bool, str | None, Any]:
    """Validate JSON, SQL safety, and SQLite execution without using ground truth.

    Returns (ok, error_message, canonical_result_key).
    """
    parsed = parse_completion(completion)
    obj = parsed.obj
    if obj is None:
        return False, "invalid JSON: reply must be a single JSON object", None

    tool = obj.get("tool")
    if tool == "unanswerable":
        reason = obj.get("reason")
        if isinstance(reason, str) and reason.strip():
            return True, None, ("unanswerable",)
        return False, "unanswerable tool requires a non-empty string reason", None

    if tool != "run_sql":
        return False, f"invalid tool '{tool}': must be 'run_sql' or 'unanswerable'", None

    sql = obj.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        return False, "missing non-empty 'sql' string for run_sql", None

    if not _is_safe_select(sql):
        return False, "SQL must be a single read-only SELECT or WITH query", None

    try:
        rows = conn.execute(sql).fetchall()
    except sqlite3.Error as exc:
        return False, f"SQLite error: {exc}", None

    return True, None, ("run_sql", _canonical_rows(rows))


def build_retry_messages(
    base_messages: list[dict[str, str]],
    first_completion: str,
    feedback: str,
) -> list[dict[str, str]]:
    """Build a 1-turn follow-up prompt containing the local validation/SQLite error."""
    return [
        *base_messages,
        {"role": "assistant", "content": first_completion},
        {
            "role": "user",
            "content": (
                f"Your previous response failed execution ({feedback}). "
                "Fix the query using only tables and columns from the schema, "
                "or return unanswerable if the schema cannot answer the question. "
                "Reply with ONLY a single JSON object."
            ),
        },
    ]


def select_majority_candidate(
    conn: sqlite3.Connection, completions: list[str]
) -> tuple[int, int]:
    """Pick the most frequent executable candidate by canonical result set.

    Returns (selected_index, num_executable). Falls back to index 0 if none execute.
    """
    if not completions:
        raise ValueError("completions must be non-empty")

    keys: list[tuple[int, Any]] = []
    for idx, comp in enumerate(completions):
        ok, _, key = check_executable(conn, comp)
        if ok:
            keys.append((idx, key))

    if not keys:
        return 0, 0

    counts = Counter(key for _, key in keys)
    first_idx: dict[Any, int] = {}
    for idx, key in keys:
        first_idx.setdefault(key, idx)

    best_key = max(counts, key=lambda k: (counts[k], -first_idx[k]))
    return first_idx[best_key], len(keys)


def family_key(task: Any) -> str:
    """Literal-normalized SQL family key matching dataset.py's split logic."""
    text = " ".join((task.reference_sql or task.question).casefold().split())
    return re.sub(r"'(?:''|[^'])*'|\b\d+(?:\.\d+)?\b", "?", text)


def summarize_probe_arm(rows: list[dict[str, Any]], tasks_by_id: dict[str, Any]) -> dict[str, Any]:
    """Aggregate task-level and family-macro accuracy for a probe arm."""
    n = len(rows)
    if n == 0:
        raise ValueError("rows must be non-empty")

    families: dict[str, list[dict[str, Any]]] = {}
    by_tier: dict[str, dict[str, int]] = {}
    for row in rows:
        task = tasks_by_id[row["task_id"]]
        families.setdefault(family_key(task), []).append(row)
        tb = by_tier.setdefault(
            row["tier"],
            {"n": 0, "greedy": 0, "retry1": 0, "maj_vote": 0, "oracle": 0},
        )
        tb["n"] += 1
        tb["greedy"] += int(bool(row["greedy"]["exact_match"]))
        tb["retry1"] += int(bool(row["retry1"]["exact_match"]))
        tb["maj_vote"] += int(bool(row["maj_vote"]["exact_match"]))
        tb["oracle"] += int(bool(row["oracle_pass_k"]))

    def _macro(getter) -> float:
        scores = [
            sum(int(bool(getter(r))) for r in frows) / len(frows)
            for frows in families.values()
        ]
        return round(sum(scores) / len(scores), 4)

    greedy_ok = sum(1 for r in rows if r["greedy"]["exact_match"])
    retry1_ok = sum(1 for r in rows if r["retry1"]["exact_match"])
    maj_ok = sum(1 for r in rows if r["maj_vote"]["exact_match"])
    oracle_ok = sum(1 for r in rows if r["oracle_pass_k"])
    strict_json = sum(1 for r in rows if r["greedy"]["json_valid"])
    retry_triggered = sum(1 for r in rows if r["retry1"]["triggered"])
    retry_fixed = sum(
        1 for r in rows if not r["greedy"]["exact_match"] and r["retry1"]["exact_match"]
    )

    return {
        "n_tasks": n,
        "n_families": len(families),
        "greedy_exact": greedy_ok,
        "greedy_acc": round(greedy_ok / n, 4),
        "greedy_family_macro": _macro(lambda r: r["greedy"]["exact_match"]),
        "greedy_strict_json": round(strict_json / n, 4),
        "retry1_exact": retry1_ok,
        "retry1_acc": round(retry1_ok / n, 4),
        "retry1_family_macro": _macro(lambda r: r["retry1"]["exact_match"]),
        "retry1_triggered": retry_triggered,
        "retry1_fixed": retry_fixed,
        "maj_vote_exact": maj_ok,
        "maj_vote_acc": round(maj_ok / n, 4),
        "maj_vote_family_macro": _macro(lambda r: r["maj_vote"]["exact_match"]),
        "oracle_pass_k": oracle_ok,
        "oracle_pass_k_acc": round(oracle_ok / n, 4),
        "oracle_family_macro": _macro(lambda r: r["oracle_pass_k"]),
        "by_tier": by_tier,
    }
