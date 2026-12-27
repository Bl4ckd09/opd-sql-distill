"""Unit tests for rollout difficulty summaries."""

from __future__ import annotations

import pytest

from opd_sql.difficulty import summarize


def _row(task_id, tier, rewards, exact):
    return {"task_id": task_id, "tier": tier, "rewards": rewards, "exact": exact}


def test_classifies_always_right_always_wrong_and_mixed():
    rows = [
        _row("a", "filter", [1.0, 1.0, 1.0, 1.0], [True, True, True, True]),
        _row("b", "join", [0.0, 0.2, 0.0, 0.1], [False, False, False, False]),
        _row("c", "filter", [1.0, 0.0, 1.0, 0.2], [True, False, True, False]),
    ]
    summary = summarize(rows, group_size=2)
    assert summary["always_right"] == 1
    assert summary["always_wrong"] == 1
    assert summary["mixed"] == 1
    assert summary["by_tier"]["filter"] == {"always_right": 1, "always_wrong": 0, "mixed": 1}
    assert summary["by_tier"]["join"] == {"always_right": 0, "always_wrong": 1, "mixed": 0}


def test_group_fractions_two_exact_of_four_group_size_two():
    rows = [_row("t", "filter", [1.0, 1.0, 0.0, 0.0], [True, True, False, False])]
    summary = summarize(rows, group_size=2)
    assert summary["all_right"] == pytest.approx(1 / 6)
    assert summary["all_wrong"] == pytest.approx(1 / 6)
    assert summary["group_mixed"] == pytest.approx(4 / 6)


def test_all_wrong_group_with_different_rewards_is_not_zero_signal():
    rows = [_row("t", "filter", [0.0, 0.2, 0.4, 0.6], [False, False, False, False])]
    summary = summarize(rows, group_size=2)
    assert summary["all_wrong"] == pytest.approx(1.0)
    assert summary["zero_signal"] == pytest.approx(0.0)
    assert summary["zero_signal_wrong"] == pytest.approx(0.0)


def test_too_few_samples_raises():
    rows = [_row("t", "filter", [1.0, 0.0], [True, False])]
    with pytest.raises(ValueError):
        summarize(rows, group_size=4)
