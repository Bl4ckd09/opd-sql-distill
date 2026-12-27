"""Classify train-task rollouts and expected GRPO group composition."""

from __future__ import annotations

from collections import Counter
from math import comb


def _comb_frac(successes: int, n: int, k: int) -> float:
    if successes < k:
        return 0.0
    return comb(successes, k) / comb(n, k)


def mixed_task_ids(rows) -> list[str]:
    ids = []
    for row in rows:
        exact = row["exact"]
        if any(exact) and not all(exact):
            ids.append(row["task_id"])
    return ids


def summarize(rows, group_size: int = 4) -> dict:
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    if not rows:
        raise ValueError("no rows")

    always_right = always_wrong = mixed = 0
    by_tier: dict[str, dict[str, int]] = {}
    sum_all_right = sum_all_wrong = sum_group_mixed = 0.0
    sum_zero = sum_zero_right = sum_zero_wrong = 0.0
    reward_sum = 0.0
    exact_sum = 0
    n_samples = 0

    for row in rows:
        exact = list(row["exact"])
        rewards = list(row["rewards"])
        n = len(exact)
        if n != len(rewards):
            raise ValueError(f"{row['task_id']}: exact and rewards length mismatch")
        if n < group_size:
            raise ValueError(
                f"{row['task_id']} has {n} samples, fewer than group_size={group_size}"
            )

        n_exact = sum(1 for flag in exact if flag)
        if n_exact == n:
            label = "always_right"
            always_right += 1
        elif n_exact == 0:
            label = "always_wrong"
            always_wrong += 1
        else:
            label = "mixed"
            mixed += 1

        tier = row["tier"]
        bucket = by_tier.setdefault(tier, {"always_right": 0, "always_wrong": 0, "mixed": 0})
        bucket[label] += 1

        p_all_right = _comb_frac(n_exact, n, group_size)
        p_all_wrong = _comb_frac(n - n_exact, n, group_size)
        sum_all_right += p_all_right
        sum_all_wrong += p_all_wrong
        sum_group_mixed += 1.0 - p_all_right - p_all_wrong

        reward_counts = Counter(rewards)
        p_zero = sum(_comb_frac(c, n, group_size) for c in reward_counts.values())
        wrong_reward_counts = Counter(r for r, flag in zip(rewards, exact) if not flag)
        p_zero_wrong = sum(_comb_frac(c, n, group_size) for c in wrong_reward_counts.values())
        sum_zero += p_zero
        sum_zero_right += p_all_right
        sum_zero_wrong += p_zero_wrong

        reward_sum += sum(rewards)
        exact_sum += n_exact
        n_samples += n

    n_tasks = len(rows)
    return {
        "n_tasks": n_tasks,
        "always_right": always_right,
        "always_wrong": always_wrong,
        "mixed": mixed,
        "by_tier": dict(sorted(by_tier.items())),
        "all_right": sum_all_right / n_tasks,
        "all_wrong": sum_all_wrong / n_tasks,
        "group_mixed": sum_group_mixed / n_tasks,
        "zero_signal": sum_zero / n_tasks,
        "zero_signal_right": sum_zero_right / n_tasks,
        "zero_signal_wrong": sum_zero_wrong / n_tasks,
        "mean_reward": reward_sum / n_samples,
        "exact_rate": exact_sum / n_samples,
        "group_size": group_size,
    }


def render(summary: dict) -> str:
    lines = [
        (
            f"tasks {summary['n_tasks']}  always_right {summary['always_right']}  "
            f"always_wrong {summary['always_wrong']}  mixed {summary['mixed']}"
        ),
        f"{'tier':<14} {'right':>5} {'wrong':>5} {'mixed':>5}",
    ]
    for tier, counts in summary["by_tier"].items():
        lines.append(
            f"{tier:<14} {counts['always_right']:5d} {counts['always_wrong']:5d} {counts['mixed']:5d}"
        )
    lines.append(
        f"group G={summary['group_size']}  all_right {summary['all_right']:.4f}  "
        f"all_wrong {summary['all_wrong']:.4f}  mixed {summary['group_mixed']:.4f}"
    )
    lines.append(
        f"zero_signal {summary['zero_signal']:.4f}  "
        f"right {summary['zero_signal_right']:.4f}  wrong {summary['zero_signal_wrong']:.4f}"
    )
    lines.append(
        f"mean_reward {summary['mean_reward']:.4f}  exact_rate {summary['exact_rate']:.4f}"
    )
    return "\n".join(lines)
