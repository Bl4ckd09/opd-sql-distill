"""Unit tests for counterexample-driven adversarial SQLite fixtures and verifier."""

from __future__ import annotations

import json

from opd_sql.counterexample import CounterexampleVerifier
from opd_sql.dataset import get_tasks
from opd_sql.ood_db import OOD_TASKS


def test_all_reference_answers_pass_counterexample_verifier():
    for suite, tasks in [
        ("train", get_tasks("train")),
        ("saas", get_tasks("eval")),
        ("health", OOD_TASKS),
    ]:
        with CounterexampleVerifier(suite, include_seeds=False) as verifier:
            for task in tasks:
                vr = verifier.score(task, task.reference_completion())
                assert vr.exact_match and vr.reward == 1.0, (suite, task.task_id, vr)


def test_counterexample_catches_known_saas_failure_modes():
    eval_by_id = {t.task_id: t for t in get_tasks("eval")}
    with CounterexampleVerifier("saas", include_seeds=False) as verifier:
        # 1. error_count > 0 denominator bug (sql_157)
        t_rate = eval_by_id["sql_157"]
        bad_rate = json.dumps({"tool": "run_sql", "sql": t_rate.reference_sql + " AND error_count > 0"})
        vr = verifier.score(t_rate, bad_rate)
        assert not vr.exact_match and vr.failed_seed == "adv_zero_nulls"

        # 2. Unasked status = 'active' filter (sql_013)
        t_seats = eval_by_id["sql_013"]
        bad_seats = json.dumps({"tool": "run_sql", "sql": t_seats.reference_sql + " AND status = 'active'"})
        vr = verifier.score(t_seats, bad_seats)
        assert not vr.exact_match and vr.failed_seed == "adv_zero_nulls"

        # 3. company_name LIKE '%Fintech%' instead of industry = 'Fintech' (sql_114)
        t_ind = eval_by_id["sql_114"]
        bad_ind = json.dumps(
            {
                "tool": "run_sql",
                "sql": (
                    "SELECT SUM(u.error_count) FROM usage_events u "
                    "JOIN accounts a ON u.account_id = a.account_id "
                    "WHERE a.company_name LIKE '%Fintech%' AND u.event_month = '2026-11'"
                ),
            }
        )
        vr = verifier.score(t_ind, bad_ind)
        assert not vr.exact_match and vr.failed_seed == "adv_zero_nulls"


def test_shaped_reward_separates_partial_from_always_wrong():
    eval_by_id = {t.task_id: t for t in get_tasks("eval")}
    t_rate = eval_by_id["sql_157"]
    # Always wrong query
    always_wrong = json.dumps({"tool": "run_sql", "sql": "SELECT 0.0"})
    # Reference query
    exact = t_rate.reference_completion()
    # Passes some seeds (e.g. seed 42) or fails adversarial: test monotonic ordering
    with CounterexampleVerifier("train", include_seeds=True, shaped=True) as verifier:
        train_task = get_tasks("train")[0]
        r_wrong = verifier.score(train_task, always_wrong).reward
        r_exact = verifier.score(train_task, train_task.reference_completion()).reward
        assert r_wrong == 0.4
        assert r_exact == 1.0

        # Query that only returns right answer on adv_zero_nulls? Check range [0.4, 0.7]
        vr_bad_rate = verifier.score(
            next(t for t in get_tasks("train") if t.expected_tool == "run_sql"),
            always_wrong,
        )
        assert 0.4 <= vr_bad_rate.reward <= 0.7


def test_multi_schema_reward_verifier_handles_saas_and_synth():
    from opd_sql.counterexample import MultiSchemaRewardVerifier
    from opd_sql.synth_schemas import get_synth_tasks

    saas_t = get_tasks("train")[0]
    ecom_t = get_synth_tasks("ecom")[0]
    log_t = get_synth_tasks("logistics")[0]
    hr_t = get_synth_tasks("hr")[0]

    with MultiSchemaRewardVerifier(shaped=True) as v:
        for t in (saas_t, ecom_t, log_t, hr_t):
            vr = v.score(t, t.reference_completion())
            assert vr.exact_match and vr.reward == 1.0, (t.task_id, vr)
            bad = v.score(t, json.dumps({"tool": "run_sql", "sql": "SELECT -999999"}))
            assert not bad.exact_match and bad.reward == 0.4
