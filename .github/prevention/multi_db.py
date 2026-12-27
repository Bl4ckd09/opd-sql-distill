"""Require the training and evaluation verifiers to reject fixture-specific answers."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path("src").resolve()))
from opd_sql.dataset import Task
from opd_sql.multi_db import MultiDBVerifier


def probe(suite, truncate):
    rate = ("SELECT ROUND(100.0 * SUM(error_count) / SUM(api_calls), 4) "
            "FROM usage_events WHERE event_month = '2026-07'")
    task = Task("fixture", "eval", "analytics", "Overall API error rate", "run_sql", rate)
    filtered = json.dumps({"tool": "run_sql", "sql": rate + " AND error_count > 0"})
    with MultiDBVerifier(suite) as verifier:
        if truncate:
            verifier.seeds = verifier.seeds[:1]
        result = verifier.score(task, filtered)
        return (not result.exact_match and result.reward < 1
                and verifier.score(task, task.reference_completion()).exact_match)


print(json.dumps({
    "evaluation_rejects_filter": probe("saas", sys.argv[1] == "mutant"),
    "training_rejects_filter": probe("train", False),
}))
