"""Replay a fixed completion across deterministic, read-only SQLite fixtures."""
from contextlib import ExitStack
from dataclasses import replace

from opd_sql.db import build_database
from opd_sql.ood_db import build_ood_database
from opd_sql.verifier import VerifyResult, verify_completion

# Preserve the original fixture first, followed by 50 unseen database draws.
SEEDS = {
    "saas": (42, *(s for s in range(51) if s != 42)),
    "health": (99, *range(50)),
    "train": tuple(range(100, 108)),
}


class MultiDBVerifier(ExitStack):
    """Reuse the same fixture pool across tasks. Stop at the first failure."""

    def __init__(self, suite: str):
        super().__init__()
        self.suite = suite
        self.seeds = SEEDS[suite]
        self.factory = build_ood_database if suite == "health" else build_database
        self.connections = {}

    @property
    def protocol(self):
        return {"name": "all_seeds_v1", "suite": self.suite, "seeds": list(self.seeds)}

    def _database(self, seed):
        if seed not in self.connections:
            db = self.factory(seed=seed)
            self.callback(db.close)
            db.execute("PRAGMA query_only = ON")
            self.connections[seed] = db
        return self.connections[seed]

    def score(self, task, completion: str) -> VerifyResult:
        if task.task_id.startswith("ood_") != (self.suite == "health"):
            raise ValueError(f"Wrong fixture suite for {task.task_id}")
        for seed in self.seeds:
            result = verify_completion(self._database(seed), task, completion)
            if not result.exact_match:
                if result.sql_safe and task.reference_sql:
                    return replace(result, failed_seed=seed)
                return result
            if task.expected_tool == "unanswerable":
                return result
        return result
