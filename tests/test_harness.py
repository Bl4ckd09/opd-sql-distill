"""Local unit tests for the enterprise SQL DB, dataset, verifier, NGU sampler, and report."""

from __future__ import annotations

import json
import random
from pathlib import Path

from opd_sql.dataset import ALL_TASKS, export_jsonl, get_tasks
from opd_sql.db import build_database
from opd_sql.ngu import NGUStats, sample_group_with_ngu
from opd_sql.report import render_markdown
from opd_sql.verifier import verify_completion


def test_database_is_deterministic_and_populated():
    c1 = build_database()
    c2 = build_database()
    for tbl in ("plans", "accounts", "invoices", "support_tickets", "usage_events"):
        r1 = c1.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        r2 = c2.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        assert r1 == r2 and r1 > 0


def test_all_reference_tasks_execute_and_score_exact_match():
    conn = build_database()
    train = get_tasks("train")
    eval_set = get_tasks("eval")
    assert len(train) >= 140
    assert len(eval_set) >= 45
    assert {t.task_id for t in train}.isdisjoint({t.task_id for t in eval_set})

    tiers = {t.tier for t in ALL_TASKS}
    assert tiers == {"filter", "aggregate", "join", "analytics", "unanswerable"}

    for task in ALL_TASKS:
        res = verify_completion(conn, task, task.reference_completion())
        assert res.exact_match, f"{task.task_id} failed: {res}"
        assert res.reward == 1.0


def test_verifier_catches_bad_json_unsafe_sql_and_wrong_tool():
    conn = build_database()
    ans_task = next(t for t in ALL_TASKS if t.expected_tool == "run_sql")
    unans_task = next(t for t in ALL_TASKS if t.expected_tool == "unanswerable")

    # Bad JSON
    r = verify_completion(conn, ans_task, "SELECT 1;")
    assert not r.json_valid and r.reward == 0.0

    # Fenced JSON works
    fenced = f"```json\n{ans_task.reference_completion()}\n```"
    assert verify_completion(conn, ans_task, fenced).exact_match

    # Unsafe SQL blocked
    unsafe = json.dumps({"tool": "run_sql", "sql": "DROP TABLE accounts"})
    r = verify_completion(conn, ans_task, unsafe)
    assert not r.sql_safe and r.reward == 0.2

    # Multi-statement injection blocked
    inject = json.dumps({"tool": "run_sql", "sql": "SELECT 1; DELETE FROM accounts"})
    r = verify_completion(conn, ans_task, inject)
    assert not r.sql_safe

    # Unanswerable task answered with SQL fails
    wrong_unans = json.dumps({"tool": "run_sql", "sql": "SELECT COUNT(*) FROM accounts"})
    r = verify_completion(conn, unans_task, wrong_unans)
    assert not r.exact_match and r.reward == 0.1


def test_ngu_resamples_all_wrong_groups_and_recovers():
    calls = {"n": 0}

    def rollout_fn():
        calls["n"] += 1
        if calls["n"] == 1:
            return ["a", "b", "c", "d"], [0.2, 0.2, 0.2, 0.2]
        return ["a", "b", "c", "d"], [0.2, 1.0, 0.4, 0.2]

    stats = NGUStats()
    _, rewards = sample_group_with_ngu(
        rollout_fn, resample_prob=1.0, max_retries=2, rng=random.Random(0), stats=stats
    )
    assert max(rewards) == 1.0
    assert stats.resamples_triggered == 1
    assert stats.recovered_groups == 1
    assert stats.recovery_rate == 1.0


def test_export_and_report(tmp_path: Path):
    train_p, eval_p = export_jsonl(tmp_path / "data")
    assert train_p.exists() and eval_p.exists()

    res_dir = tmp_path / "results"
    res_dir.mkdir()
    sample = {
        "arm": "baseline_student",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "gpu_cost_usd": 0.04,
        "results": [
            {
                "task_id": "sql_001",
                "tier": "filter",
                "exact_match": True,
                "json_valid": True,
                "sql_executed": True,
                "latency_ms": 120.0,
            }
        ],
    }
    (res_dir / "baseline_student.json").write_text(json.dumps(sample))
    md = render_markdown(res_dir)
    assert "baseline_student" in md and "100.0%" in md


def test_ood_healthcare_schema_and_all_40_tasks():
    from opd_sql.ood_db import OOD_TASKS, build_ood_database

    conn = build_ood_database()
    assert len(OOD_TASKS) == 40
    assert {t.tier for t in OOD_TASKS} == {"filter", "aggregate", "join", "analytics", "unanswerable"}
    for task in OOD_TASKS:
        res = verify_completion(conn, task, task.reference_completion())
        assert res.exact_match, f"{task.task_id} failed: {res}"
        assert res.reward == 1.0


def test_holdout_and_train_have_disjoint_sql_families():
    import re
    def shape(sql):
        return re.sub(r"'(?:''|[^'])*'|\b\d+(?:\.\d+)?\b", "?", sql.lower())

    train, holdout = get_tasks("train"), get_tasks("eval")
    assert {shape(t.reference_sql) for t in train if t.reference_sql}.isdisjoint(
        shape(t.reference_sql) for t in holdout if t.reference_sql
    )
    assert {t.question.casefold() for t in train}.isdisjoint(t.question.casefold() for t in holdout)
    assert {t.tier for t in train} == {t.tier for t in holdout}


def test_precision_and_refusal_accounting():
    from opd_sql.dataset import Task
    conn = build_database()
    for actual, expected in [("20.0001", "20"), ("9007199254740993", "9007199254740992")]:
        task = Task("t", "eval", "filter", "value", "run_sql", "SELECT " + expected)
        result = verify_completion(conn, task, json.dumps({"tool": "run_sql", "sql": "SELECT " + actual}))
        assert result.sql_executed and not result.exact_match
    refusal = next(t for t in ALL_TASKS if t.expected_tool == "unanswerable")
    result = verify_completion(conn, refusal, refusal.reference_completion())
    assert result.exact_match and not result.sql_executed


def _score(conn, ref_sql, pred_sql, order_sensitive=False):
    from opd_sql.dataset import Task

    task = Task("t", "eval", "aggregate", "q", "run_sql", ref_sql, order_sensitive)
    return verify_completion(conn, task, json.dumps({"tool": "run_sql", "sql": pred_sql}))


def test_unrounded_avg_matches_round_2_reference():
    conn = build_database()
    r = _score(conn, "SELECT ROUND(60.97872340425532, 2)", "SELECT 60.97872340425532")
    assert r.exact_match and r.reward == 1.0


def test_round_2_off_by_0_01_fails():
    conn = build_database()
    r = _score(conn, "SELECT ROUND(1.23, 2)", "SELECT 1.24")
    assert r.sql_executed and not r.exact_match


def test_float_noise_1e_10_passes_without_round():
    conn = build_database()
    r = _score(conn, "SELECT 1.0", "SELECT 1.0 + 1e-10")
    assert r.exact_match and r.reward == 1.0


def test_0_001_diff_without_round_fails():
    conn = build_database()
    r = _score(conn, "SELECT 1.0", "SELECT 1.001")
    assert r.sql_executed and not r.exact_match


def test_unordered_rows_match_when_sort_order_differs():
    conn = build_database()
    # String-sort of rounded refs is 1.1 then 1.09; unrounded preds sort 1.094 then 1.096.
    r = _score(
        conn,
        "SELECT ROUND(x, 2) FROM (SELECT 1.096 AS x UNION ALL SELECT 1.094)",
        "SELECT x FROM (SELECT 1.096 AS x UNION ALL SELECT 1.094)",
    )
    assert r.exact_match and r.reward == 1.0


def test_duplicate_rows_are_counted_as_multiset():
    conn = build_database()
    same = _score(
        conn,
        "SELECT x FROM (SELECT 1 AS x UNION ALL SELECT 1)",
        "SELECT x FROM (SELECT 1 AS x UNION ALL SELECT 1)",
    )
    collapsed = _score(
        conn,
        "SELECT x FROM (SELECT 1 AS x UNION ALL SELECT 1)",
        "SELECT x FROM (SELECT 1 AS x UNION ALL SELECT 2)",
    )
    assert same.exact_match and same.reward == 1.0
    assert collapsed.sql_executed and not collapsed.exact_match


def test_unordered_1500_identical_rows_match_without_recursion():
    conn = build_database()
    identical = (
        "WITH RECURSIVE seq(n) AS ("
        "SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < 1500"
        ") SELECT 1 FROM seq"
    )
    mismatch = (
        "WITH RECURSIVE seq(n) AS ("
        "SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < 1500"
        ") SELECT CASE WHEN n = 1500 THEN 2 ELSE 1 END FROM seq"
    )
    same = _score(conn, identical, identical)
    diff = _score(conn, identical, mismatch)
    assert same.exact_match and same.reward == 1.0
    assert diff.sql_executed and not diff.exact_match


def test_order_sensitive_wrong_order_fails():
    conn = build_database()
    r = _score(
        conn,
        "SELECT x FROM (SELECT 1 AS x UNION ALL SELECT 2)",
        "SELECT x FROM (SELECT 2 AS x UNION ALL SELECT 1)",
        order_sensitive=True,
    )
    assert r.sql_executed and not r.exact_match


def test_nested_paren_round_4():
    conn = build_database()
    ref = (
        "SELECT ROUND(SUM(CASE WHEN a = 'b' THEN 1 ELSE 0 END) * 1.0 / COUNT(*), 4) "
        "FROM (SELECT 'b' AS a UNION ALL SELECT 'c' UNION ALL SELECT 'b')"
    )
    pred = (
        "SELECT SUM(CASE WHEN a = 'b' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) "
        "FROM (SELECT 'b' AS a UNION ALL SELECT 'c' UNION ALL SELECT 'b')"
    )
    r = _score(conn, ref, pred)
    assert r.exact_match and r.reward == 1.0


def test_execution_rate_excludes_refusals(tmp_path):
    from opd_sql.report import summarize_arm
    path = tmp_path / "arm.json"
    rows = [dict(tier=tier, exact_match=True, json_valid=True, latency_ms=1,
                 sql_executed=tier == "filter") for tier in ("filter", "unanswerable")]
    path.write_text(json.dumps({"results": rows}))
    assert summarize_arm(path)["sql_exec_pct"] == 100
