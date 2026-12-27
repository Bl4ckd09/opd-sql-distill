"""Check scorer and report independently on disposable synthetic results."""
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path("src").resolve()))
from opd_sql.dataset import Task
from opd_sql import report
from opd_sql.verifier import verify_completion


def probe(mutant):
    task = Task("fixture", "eval", "filter", "Return one", "run_sql", "SELECT 1")
    raw = task.reference_completion()
    responses = [raw, "Answer: " + raw, f"```json\n{raw}\n```", "[]"]
    db = sqlite3.connect(":memory:")
    scores = [verify_completion(db, task, text) for text in responses]
    db.close()

    # Supply inflated historical flags. Only the first response is standalone.
    rows = [dict(completion=text, json_valid=True, tier="filter", exact_match=False,
                 sql_executed=False, latency_ms=1) for text in responses]
    if mutant:
        # Inject the historical defect into the report process only.
        parse = report.parse_completion
        report.parse_completion = lambda text: replace(parse(text), recovered=False)
    path = Path("fixture.json")
    path.write_text(json.dumps({"results": rows}))
    summary = report.summarize_arm(path)
    return dict(
        strict_flags=[r.json_valid for r in scores] == [True, False, False, False],
        recovery_flags=[r.json_recovered for r in scores] == [False, True, True, False],
        scoring_preserved=[r.exact_match for r in scores] == [True, True, True, False],
        report_reparsed=summary["json_pct"] == 25 and summary["json_recovered_pct"] == 50
        and "| 25.0% | 50.0% |" in report.render_markdown(path.parent),
    )


print(json.dumps(probe(sys.argv[1] == "mutant")))
