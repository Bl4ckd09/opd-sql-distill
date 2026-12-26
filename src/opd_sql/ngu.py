"""Never Give Up (NGU) adaptive GRPO resampling controller.

Implements the core mechanism from Nathan Lambert / Noukhov et al. (2026):
when a GRPO rollout group produces all-wrong completions (zero reward variance -> zero gradient),
resample the prompt with probability P (default 0.9) up to max_retries to recover a non-zero gradient batch.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, TypeVar

T = TypeVar("T")


@dataclass
class NGUStats:
    total_groups: int = 0
    zero_grad_groups: int = 0
    resamples_triggered: int = 0
    recovered_groups: int = 0

    @property
    def recovery_rate(self) -> float:
        if self.resamples_triggered == 0:
            return 0.0
        return self.recovered_groups / self.resamples_triggered


def is_all_wrong_group(rewards: list[float], threshold: float = 0.99) -> bool:
    """Return True when no completion in the group achieved exact match."""
    return len(rewards) > 0 and all(r < threshold for r in rewards)


def has_nonzero_advantage(rewards: list[float], eps: float = 1e-6) -> bool:
    """Return True when the group has non-zero reward spread for GRPO."""
    if len(rewards) < 2:
        return False
    return (max(rewards) - min(rewards)) > eps


def sample_group_with_ngu(
    rollout_fn: Callable[[], tuple[list[T], list[float]]],
    *,
    resample_prob: float = 0.9,
    max_retries: int = 2,
    rng: random.Random | None = None,
    stats: NGUStats | None = None,
) -> tuple[list[T], list[float]]:
    """Run rollout_fn and adaptively resample all-wrong zero-gradient groups."""
    r = rng or random.Random()
    if stats is not None:
        stats.total_groups += 1

    completions, rewards = rollout_fn()
    if not is_all_wrong_group(rewards) and has_nonzero_advantage(rewards):
        return completions, rewards

    if not has_nonzero_advantage(rewards):
        if stats is not None:
            stats.zero_grad_groups += 1

    if is_all_wrong_group(rewards):
        for _ in range(max_retries):
            if r.random() >= resample_prob:
                break
            if stats is not None:
                stats.resamples_triggered += 1
            cand_completions, cand_rewards = rollout_fn()
            # Keep the resampled group if it yields higher max reward or non-zero spread
            if max(cand_rewards) > max(rewards) or (
                has_nonzero_advantage(cand_rewards) and not has_nonzero_advantage(rewards)
            ):
                completions, rewards = cand_completions, cand_rewards
                if not is_all_wrong_group(rewards) and has_nonzero_advantage(rewards):
                    if stats is not None:
                        stats.recovered_groups += 1
                    break

    return completions, rewards
