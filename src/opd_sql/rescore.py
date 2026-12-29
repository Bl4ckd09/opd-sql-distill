"""Recompute evaluation and rollout scores without modifying the saved runs."""
import argparse
import csv
import json
import sys
from itertools import groupby
from contextlib import ExitStack
from pathlib import Path

from opd_sql.dataset import ALL_TASKS
from opd_sql.multi_db import MultiDBVerifier, SEEDS
from opd_sql.ood_db import OOD_TASKS

TASKS = {t.task_id: t for t in [*ALL_TASKS, *OOD_TASKS]}


def replay_rollouts(data, verifier):
    """Regrade the saved training samples before selecting mixed-difficulty tasks."""
    if verifier.suite != "train":
        raise ValueError("Rollouts require training fixtures")
    if not data["rows"]:
        raise ValueError("Empty rollout set")
    rows = []
    for row in data["rows"]:
        task = TASKS[row["task_id"]]
        texts = row["completions"]
        if (task.split != "train" or row["tier"] != task.tier or not texts
                or len(texts) != data["samples"] or len(row["exact"]) != len(texts)):
            raise ValueError(f"Invalid training samples for {task.task_id}")
        scores = [verifier.score(task, text) for text in texts]
        rows.append(dict(row, exact=[s.exact_match for s in scores],
                         rewards=[s.reward for s in scores], failed_seeds=[s.failed_seed for s in scores]))
    if len(rows) != len({r["task_id"] for r in rows}):
        raise ValueError("Duplicate rollout task")
    return rows


def evaluation(data, verifier):
    seen = set()
    for row in data["results"]:
        key = row["task_id"]
        task = TASKS[key]
        if key in seen or row["tier"] != task.tier:
            raise ValueError(f"Invalid task {key}")
        seen.add(key)
        score = verifier.score(task, row["completion"])
        yield key, 0, row["exact_match"], score.exact_match, score.reward, score.failed_seed


def _probe_rows(rows, verifier):
    seen = set()
    for row in rows:
        key = row["task_id"]
        task = TASKS[key]
        if key in seen or row["tier"] != task.tier:
            raise ValueError(f"Invalid task {key}")
        seen.add(key)
        greedy = row["greedy"]
        score = verifier.score(task, greedy["completion"])
        yield key, 0, greedy["exact_match"], score.exact_match, score.reward, score.failed_seed


def replay(folder):
    with ExitStack() as stack:
        pool = {suite: stack.enter_context(MultiDBVerifier(suite)) for suite in SEEDS}
        for path in sorted(folder.rglob("*.json")):
            source = str(path.relative_to(folder))
            data = json.loads(path.read_text())
            if "dataset" in data or "hourly_rate_usd" in data or "repair_eval" in data:
                continue
            if "rows" in data:
                new = replay_rollouts(data, pool["train"])
                for old, row in zip(data["rows"], new, strict=True):
                    for i, saved in enumerate(old["exact"]):
                        yield (source, "train", row["task_id"], i, saved, row["exact"][i],
                               row["rewards"][i], row["failed_seeds"][i])
                continue
            if "arms" in data and isinstance(data["arms"], dict):
                for arm_key, arm in data["arms"].items():
                    suite = arm["suite"]
                    for result in _probe_rows(arm["rows"], pool[suite]):
                        yield (f"{source}#{arm_key}", suite, *result)
                continue
            if "saas" in data and "health" in data and "rows" in data["saas"]:
                for suite in ("saas", "health"):
                    for result in _probe_rows(data[suite]["rows"], pool[suite]):
                        yield (source, suite, *result)
                continue
            if "id" in data or "ood" in data:
                arms = [("saas", data["id"]), ("health", data["ood"])]
            else:
                arms = [(None, data)]
            for expected, arm in arms:
                rows = arm["results"]
                if not rows:
                    raise ValueError(f"No results for {source}")
                suite = "health" if rows[0]["task_id"].startswith("ood_") else "saas"
                if expected and expected != suite:
                    raise ValueError(f"Wrong arm for {source}")
                for result in evaluation(arm, pool[suite]):
                    yield (source, suite, *result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file to preserve the previous replay")
    rows = list(replay(args.results))
    if not rows:
        raise ValueError("No saved completions found")
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["source", "suite", "task", "sample", "saved", "exact", "reward", "failed_seed"])
        writer.writerows(rows)
    print("source,suite,total,saved_correct,all_correct")
    for (source, suite), entries in groupby(rows, key=lambda row: row[:2]):
        group = list(entries)
        print(source, suite, len(group), sum(r[4] for r in group), sum(r[5] for r in group), sep=",")
    print(f"Rescored {len(rows)} completions from {len({r[0] for r in rows})} files", file=sys.stderr)


if __name__ == "__main__":
    main()
