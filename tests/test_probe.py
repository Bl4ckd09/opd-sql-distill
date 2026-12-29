"""Unit tests for schema-grounding, 1-turn retry, and pass@k majority vote probe."""

from __future__ import annotations

import json

from opd_sql.dataset import get_tasks
from opd_sql.db import build_database
from opd_sql.ood_db import OOD_TASKS
from opd_sql.probe import (
    build_messages,
    build_retry_messages,
    check_executable,
    family_key,
    select_majority_candidate,
    summarize_probe_arm,
)


def test_build_messages_current_and_grounded():
    saas_task = get_tasks("eval")[0]
    curr = build_messages(saas_task, "saas", "current")
    assert curr == saas_task.to_messages()

    grounded = build_messages(saas_task, "saas", "grounded")
    assert grounded[0]["role"] == "system"
    assert "Foreign keys:" in grounded[0]["content"]
    assert "accounts.plan_id -> plans.plan_id" in grounded[0]["content"]
    assert grounded[1] == {"role": "user", "content": saas_task.question}

    ood_task = OOD_TASKS[0]
    ood_grounded = build_messages(ood_task, "health", "grounded")
    assert "claims.visit_id -> visits.visit_id" in ood_grounded[0]["content"]
    assert ood_grounded[1] == {"role": "user", "content": ood_task.question}


def test_check_executable_and_retry_messages():
    conn = build_database(seed=42)
    try:
        ok, err, key = check_executable(conn, "not json")
        assert not ok and err is not None and key is None

        bad_sql = json.dumps({"tool": "run_sql", "sql": "SELECT bogus FROM accounts"})
        ok, err, key = check_executable(conn, bad_sql)
        assert not ok and "no such column: bogus" in (err or "")

        good_sql = json.dumps({"tool": "run_sql", "sql": "SELECT COUNT(*) FROM accounts"})
        ok, err, key = check_executable(conn, good_sql)
        assert ok and err is None and key[0] == "run_sql"

        refusal = json.dumps({"tool": "unanswerable", "reason": "No NPS column"})
        ok, err, key = check_executable(conn, refusal)
        assert ok and err is None and key == ("unanswerable",)

        task = get_tasks("eval")[0]
        retry_msgs = build_retry_messages(task.to_messages(), bad_sql, "SQLite error: no such column: bogus")
        assert len(retry_msgs) == 4
        assert retry_msgs[2] == {"role": "assistant", "content": bad_sql}
        assert "no such column: bogus" in retry_msgs[3]["content"]
    finally:
        conn.close()


def test_select_majority_candidate_filters_errors_and_groups_equivalent_sql():
    conn = build_database(seed=42)
    try:
        bad = json.dumps({"tool": "run_sql", "sql": "SELECT bad_col FROM accounts"})
        wrong = json.dumps({"tool": "run_sql", "sql": "SELECT COUNT(*) FROM accounts WHERE status = 'churned'"})
        right_a = json.dumps({"tool": "run_sql", "sql": "SELECT COUNT(*) FROM accounts"})
        right_b = json.dumps({"tool": "run_sql", "sql": "SELECT COUNT(account_id) AS n FROM accounts"})

        idx, n_exec = select_majority_candidate(conn, [bad, wrong, right_a, right_b])
        assert n_exec == 3
        assert idx == 2  # right_a and right_b agree -> count 2, earliest index is 2

        # All invalid falls back to 0
        idx_fallback, n_exec_zero = select_majority_candidate(conn, [bad, "broken"])
        assert idx_fallback == 0 and n_exec_zero == 0
    finally:
        conn.close()


def test_summarize_probe_arm_computes_family_macro():
    eval_tasks = get_tasks("eval")
    # Pick 3 tasks: two from the same family if available, plus one different
    by_fam: dict[str, list] = {}
    for t in eval_tasks:
        by_fam.setdefault(family_key(t), []).append(t)
    multi_fam = next(v for v in by_fam.values() if len(v) >= 2)
    single_fam = next(v for k, v in by_fam.items() if k != family_key(multi_fam[0]))
    chosen = [multi_fam[0], multi_fam[1], single_fam[0]]
    tasks_by_id = {t.task_id: t for t in chosen}

    rows = [
        {
            "task_id": chosen[0].task_id,
            "tier": chosen[0].tier,
            "greedy": {"exact_match": True, "json_valid": True},
            "retry1": {"exact_match": True, "triggered": False},
            "maj_vote": {"exact_match": True},
            "oracle_pass_k": True,
        },
        {
            "task_id": chosen[1].task_id,
            "tier": chosen[1].tier,
            "greedy": {"exact_match": False, "json_valid": True},
            "retry1": {"exact_match": True, "triggered": True},
            "maj_vote": {"exact_match": True},
            "oracle_pass_k": True,
        },
        {
            "task_id": chosen[2].task_id,
            "tier": chosen[2].tier,
            "greedy": {"exact_match": False, "json_valid": False},
            "retry1": {"exact_match": False, "triggered": True},
            "maj_vote": {"exact_match": False},
            "oracle_pass_k": True,
        },
    ]

    summary = summarize_probe_arm(rows, tasks_by_id)
    assert summary["n_tasks"] == 3
    assert summary["n_families"] == 2
    assert summary["greedy_exact"] == 1
    assert summary["greedy_family_macro"] == 0.25  # (0.5 + 0.0) / 2
    assert summary["retry1_exact"] == 2
    assert summary["retry1_triggered"] == 2
    assert summary["retry1_fixed"] == 1
    assert summary["retry1_family_macro"] == 0.5  # (1.0 + 0.0) / 2
    assert summary["oracle_pass_k"] == 3
    assert summary["oracle_family_macro"] == 1.0
