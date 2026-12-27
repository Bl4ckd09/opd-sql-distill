import json
from pathlib import Path
import sqlite3

import pytest

from opd_sql.dataset import Task
from opd_sql.report import render_markdown, summarize_arm
from opd_sql.verifier import verify_completion


TASK = Task("json", "eval", "filter", "Return one", "run_sql", "SELECT 1")
RAW = TASK.reference_completion()


@pytest.mark.parametrize("text", [RAW, " \n" + RAW + "\t"])
def test_direct_object(text):
    result = verify_completion(sqlite3.connect(":memory:"), TASK, text)
    assert result.json_valid and not result.json_recovered
    assert result.exact_match and result.reward == 1


@pytest.mark.parametrize("text", [
    f"```json\n{RAW}\n```", "Here is the answer: " + RAW, RAW + " done", "\u00a0" + RAW
])
def test_recovery_does_not_inflate_strict_validity(text):
    result = verify_completion(sqlite3.connect(":memory:"), TASK, text)
    assert not result.json_valid and result.json_recovered
    assert result.exact_match and result.reward == 1


@pytest.mark.parametrize("text", ["", "null", "[]", f"[{RAW}]", RAW + RAW, '{"x": NaN}', '{"x": Infinity}'])
def test_not_one_json_object(text):
    result = verify_completion(sqlite3.connect(":memory:"), TASK, text)
    assert not result.json_valid and not result.json_recovered


def test_object_validity_is_independent_of_tool():
    result = verify_completion(sqlite3.connect(":memory:"), TASK, '{"tool":"unknown"}')
    assert result.json_valid and not result.exact_match


def test_report_reparses_even_when_flags_lie(tmp_path):
    rows = [dict(tier="filter", latency_ms=1, exact_match=False, sql_executed=False,
                 completion=text, json_valid=text != RAW, json_recovered=False)
            for text in [RAW, RAW + " prose", "bad", "[]"]]
    path = tmp_path / "arm.json"
    path.write_text(json.dumps({"results": rows}))
    summary = summarize_arm(path)
    assert summary["json_pct"] == 25.0
    assert summary["json_recovered_pct"] == 25.0
    assert "| 25.0% | 25.0% |" in render_markdown(tmp_path)
    del rows[1]["completion"]
    path.write_text(json.dumps({"results": rows}))
    assert summarize_arm(path)["json_pct"] is None
    assert "| N/A | N/A |" in render_markdown(tmp_path)


@pytest.mark.parametrize("file,strict,recovered", [
    ("baseline_student.json", 20, 23), ("baseline_student_ood.json", 15, 22),
    ("family_v2/baseline_student.json", 16, 32), ("grpo_lora.json", 26, 24),
])
def test_saved_results(file, strict, recovered):
    path = Path(__file__).resolve().parents[1] / "results" / file
    summary = summarize_arm(path)
    assert summary["json_pct"] == round(100 * strict / summary["n"], 1)
    assert summary["json_recovered_pct"] == round(100 * recovered / summary["n"], 1)
