"""Verification tests for multi-schema synthetic SQL training suites."""

from __future__ import annotations

import re

from opd_sql.db import SCHEMA_SQL
from opd_sql.ood_db import OOD_SCHEMA_SQL
from opd_sql.synth_schemas import (
    ALL_SYNTH_TASKS,
    ECOM_SCHEMA_SQL,
    HR_SCHEMA_SQL,
    LOGISTICS_SCHEMA_SQL,
    SCHEMA_BUILDERS,
    get_synth_tasks,
)
from opd_sql.verifier import verify_completion


def _table_names(ddl: str) -> set[str]:
    return {m.group(1).lower() for m in re.finditer(r"CREATE TABLE\s+(\w+)", ddl, re.IGNORECASE)}


def test_zero_table_overlap_with_saas_and_healthcare():
    saas_tables = _table_names(SCHEMA_SQL)
    health_tables = _table_names(OOD_SCHEMA_SQL)
    reserved = saas_tables | health_tables

    for name, ddl in [
        ("ecom", ECOM_SCHEMA_SQL),
        ("logistics", LOGISTICS_SCHEMA_SQL),
        ("hr", HR_SCHEMA_SQL),
    ]:
        tables = _table_names(ddl)
        assert tables, f"{name} has no tables"
        assert tables.isdisjoint(reserved), f"{name} overlaps reserved tables: {tables & reserved}"


def test_synth_task_counts_and_tiers():
    assert len(ALL_SYNTH_TASKS) >= 300
    assert len({t.task_id for t in ALL_SYNTH_TASKS}) == len(ALL_SYNTH_TASKS)
    for schema in ("ecom", "logistics", "hr"):
        subset = get_synth_tasks(schema)
        assert len(subset) >= 100, f"{schema} has too few tasks: {len(subset)}"
        tiers = {t.tier for t in subset}
        assert tiers == {"filter", "aggregate", "join", "analytics", "unanswerable"}


def test_every_synth_task_executes_and_matches_across_5_seeds():
    seeds = (100, 101, 102, 103, 104)
    for schema, builder in SCHEMA_BUILDERS.items():
        tasks = get_synth_tasks(schema)
        for seed in seeds:
            conn = builder(seed=seed)
            try:
                conn.execute("PRAGMA query_only = ON")
                for task in tasks:
                    vr = verify_completion(conn, task, task.reference_completion())
                    assert vr.exact_match, f"{task.task_id} failed on seed {seed}: {vr.error}"
                    assert vr.json_valid
            finally:
                conn.close()
