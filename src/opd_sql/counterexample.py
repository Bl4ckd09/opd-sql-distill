"""Counterexample-driven adversarial SQLite fixtures and verifier.

Breaks generator invariants shared across random seeds:
- SaaS: zero-error rows in every month, misleading company names, 0-child and
  multi-child fan-out rows, NULLs, equal boundary values, and group ties.
- Healthcare: 0-claim and multi-claim visits (breaking 1-claim-per-visit),
  NULL approved_usd, and group ties.
"""

from __future__ import annotations

import sqlite3
from contextlib import ExitStack
from dataclasses import replace

from opd_sql.db import SCHEMA_SQL, build_database
from opd_sql.multi_db import SEEDS
from opd_sql.ood_db import OOD_SCHEMA_SQL, build_ood_database
from opd_sql.verifier import VerifyResult, verify_completion


def build_saas_adv_zero_and_nulls() -> sqlite3.Connection:
    """Every month has zero-error high-volume rows, NULLs, and non-active accounts."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA_SQL)

    plans = [
        (1, "Starter", 49.0, 5, "starter"),
        (2, "Growth", 299.0, 25, "growth"),
        (3, "Enterprise", 1499.0, 100, "enterprise"),
        (4, "Enterprise Plus", 3999.0, 500, "enterprise"),
    ]
    conn.executemany("INSERT INTO plans VALUES (?, ?, ?, ?, ?)", plans)

    industries = ["Fintech", "Healthcare", "Logistics", "Retail", "SaaS", "Manufacturing"]
    regions = ["NA", "EMEA", "APAC"]
    statuses = ["active", "churned", "trial"]
    csms = ["Alice", "Ben", "Chloe", "David", None]

    accounts = []
    aid = 1
    for i, ind in enumerate(industries):
        for j, st in enumerate(statuses):
            # Misleading company_name deliberately embeds a DIFFERENT industry name
            decoy_ind = industries[(i + 1) % len(industries)]
            accounts.append(
                (
                    aid,
                    f"{decoy_ind}_Corp_{aid:02d}",
                    ind,
                    regions[(i + j) % len(regions)],
                    ((aid - 1) % 4) + 1,
                    10 * (aid % 5 + 1),
                    st,
                    f"2025-{(aid % 12) + 1:02d}-15",
                    csms[aid % len(csms)],
                )
            )
            aid += 1
    conn.executemany("INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", accounts)

    months = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    invoices = []
    inv_id = 1
    for m_idx, m in enumerate(months):
        for a in accounts:
            a_id, plan_id = a[0], a[4]
            price = plans[plan_id - 1][2]
            # Mix exact-equal boundary, strictly greater, overdue, void, paid
            if (a_id + m_idx) % 4 == 0:
                amt, st, pd = price, "paid", f"{m}-10"
            elif (a_id + m_idx) % 4 == 1:
                amt, st, pd = price + 250.0, "paid", f"{m}-12"
            elif (a_id + m_idx) % 4 == 2:
                amt, st, pd = price + 100.0, "overdue", None
            else:
                amt, st, pd = price, "void", None
            invoices.append((inv_id, a_id, m, amt, st, pd))
            inv_id += 1
    conn.executemany("INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?)", invoices)

    priorities = ["low", "medium", "high", "urgent"]
    categories = ["billing", "bug", "integration", "security", "onboarding"]
    t_statuses = ["open", "closed", "escalated"]
    tickets = []
    tid = 1
    for a in accounts:
        for k in range(2):
            st = t_statuses[(a[0] + k) % 3]
            res = None if st == "open" else float(4 * ((a[0] + k) % 8 + 1))
            tickets.append(
                (
                    tid,
                    a[0],
                    f"2026-{((a[0] + k) % 6) + 7:02d}-{(k + 1) * 5:02d}",
                    priorities[(a[0] + k) % 4],
                    categories[(a[0] + k) % 5],
                    st,
                    res,
                )
            )
            tid += 1
    conn.executemany("INSERT INTO support_tickets VALUES (?, ?, ?, ?, ?, ?, ?)", tickets)

    usage = []
    eid = 1
    for m_idx, m in enumerate(months):
        for a in accounts:
            # Half of accounts have error_count == 0 with large api_calls
            err = 0 if (a[0] + m_idx) % 2 == 0 else (a[0] % 7) + 1
            # Boundary: some accounts have identical api_calls in 2026-07 and 2026-12
            if a[0] % 3 == 0:
                calls = 5000
            else:
                calls = 4000 + (m_idx * 300 if a[0] % 2 == 0 else -m_idx * 200)
            usage.append((eid, a[0], m, calls, 10 + (a[0] % 20), err))
            eid += 1
    conn.executemany("INSERT INTO usage_events VALUES (?, ?, ?, ?, ?, ?)", usage)
    conn.commit()
    return conn


def build_saas_adv_fanout_and_orphans() -> sqlite3.Connection:
    """Includes accounts with 0 child rows and accounts with multiple invoices/tickets per month."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA_SQL)

    plans = [
        (1, "Starter", 49.0, 5, "starter"),
        (2, "Growth", 299.0, 25, "growth"),
        (3, "Enterprise", 1499.0, 100, "enterprise"),
        (4, "Enterprise Plus", 3999.0, 500, "enterprise"),
    ]
    conn.executemany("INSERT INTO plans VALUES (?, ?, ?, ?, ?)", plans)

    # 12 accounts: accounts 10, 11, 12 have zero invoices, zero tickets, zero usage
    accounts = [
        (1, "Retail_Decoy_1", "Fintech", "NA", 1, 5, "active", "2025-01-10", "Alice"),
        (2, "SaaS_Decoy_2", "Healthcare", "EMEA", 2, 20, "churned", "2025-02-10", "Ben"),
        (3, "Fintech_Decoy_3", "Logistics", "APAC", 3, 80, "active", "2025-03-10", None),
        (4, "Healthcare_Decoy_4", "Retail", "NA", 4, 200, "trial", "2025-04-10", "Chloe"),
        (5, "Logistics_Decoy_5", "SaaS", "EMEA", 1, 8, "churned", "2025-05-10", "David"),
        (6, "Manufacturing_Decoy_6", "Manufacturing", "APAC", 2, 30, "active", "2025-06-10", "Alice"),
        (7, "Plain_7", "Fintech", "APAC", 3, 120, "active", "2025-07-10", "Ben"),
        (8, "Plain_8", "Healthcare", "NA", 4, 300, "churned", "2025-08-10", None),
        (9, "Plain_9", "SaaS", "NA", 2, 15, "active", "2025-09-10", "Chloe"),
        (10, "Orphan_10", "Retail", "EMEA", 1, 4, "active", "2025-10-10", "David"),
        (11, "Orphan_11", "Logistics", "NA", 3, 60, "trial", "2025-11-10", None),
        (12, "Orphan_12", "Manufacturing", "APAC", 4, 400, "churned", "2025-12-10", "Alice"),
    ]
    conn.executemany("INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", accounts)

    months = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    invoices = []
    inv_id = 1
    for m in months:
        for aid in range(1, 10):
            # Account 1 and 2 get 2 invoices in the same month (fan-out trap)
            reps = 2 if aid in (1, 2) else 1
            for r in range(reps):
                st = "paid" if (aid + r) % 2 == 0 else "overdue"
                invoices.append((inv_id, aid, m, 500.0 * (aid % 3 + 1), st, f"{m}-15" if st == "paid" else None))
                inv_id += 1
    conn.executemany("INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?)", invoices)

    tickets = []
    tid = 1
    for aid in range(1, 10):
        for r in range(3 if aid in (1, 3) else 1):
            st = ["open", "closed", "escalated"][(aid + r) % 3]
            tickets.append(
                (
                    tid,
                    aid,
                    f"2026-{(aid % 6) + 7:02d}-10",
                    ["low", "medium", "high", "urgent"][(aid + r) % 4],
                    ["billing", "bug", "integration", "security", "onboarding"][(aid + r) % 5],
                    st,
                    None if st == "open" else 12.0 + r * 4.0,
                )
            )
            tid += 1
    conn.executemany("INSERT INTO support_tickets VALUES (?, ?, ?, ?, ?, ?, ?)", tickets)

    usage = []
    eid = 1
    for m_idx, m in enumerate(months):
        for aid in range(1, 10):
            err = 0 if aid in (1, 4, 7) else aid
            calls = 10000 if aid in (1, 4, 7) else 2000 + m_idx * 500
            usage.append((eid, aid, m, calls, 5 + aid, err))
            eid += 1
    conn.executemany("INSERT INTO usage_events VALUES (?, ?, ?, ?, ?, ?)", usage)
    conn.commit()
    return conn


def build_health_adv_multiclaim_and_ties() -> sqlite3.Connection:
    """Breaks 1-claim-per-visit invariant (0 claims and 2+ claims per visit) with ties and NULLs."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(OOD_SCHEMA_SQL)

    hospitals = [
        (1, "Alpha Medical", "CA", 300, 1),
        (2, "Beta General", "NY", 300, 1),
        (3, "Gamma Clinic", "TX", 150, 2),
        (4, "Delta Care", "MA", 150, 3),
    ]
    conn.executemany("INSERT INTO hospitals VALUES (?, ?, ?, ?, ?)", hospitals)

    clinicians = [
        (1, "Dr. A", "cardiology", 1, 10, 1),
        (2, "Dr. B", "oncology", 2, 10, 0),
        (3, "Dr. C", "neurology", 3, 5, 1),
        (4, "Dr. D", "pediatrics", 4, 20, 0),
        (5, "Dr. E", "orthopedics", 1, 15, 1),
        (6, "Dr. F", "cardiology", 2, 8, 0),
    ]
    conn.executemany("INSERT INTO clinicians VALUES (?, ?, ?, ?, ?, ?)", clinicians)

    visits = [
        (1, 1, 1, "2026-03-10", "emergency", 45, 1),
        (2, 1, 5, "2026-04-15", "inpatient", 30, 0),
        (3, 2, 2, "2026-05-20", "outpatient", 20, 1),
        (4, 2, 6, "2026-06-25", "telehealth", 10, 1),
        (5, 3, 3, "2026-07-12", "emergency", 60, 0),
        (6, 4, 4, "2026-08-18", "outpatient", 15, 1),
        # Visit 7 has ZERO claims
        (7, 4, 4, "2026-09-22", "telehealth", 5, 1),
    ]
    conn.executemany("INSERT INTO visits VALUES (?, ?, ?, ?, ?, ?, ?)", visits)

    # Visit 1 has TWO claims (fan-out trap); Visit 7 has ZERO claims
    claims = [
        (1, 1, "Medicare", 2000.0, 1800.0, "approved"),
        (2, 1, "Aetna", 1500.0, None, "denied"),
        (3, 2, "United", 3000.0, 2500.0, "approved"),
        (4, 3, "BlueCross", 1200.0, None, "pending"),
        (5, 4, "Medicare", 800.0, 800.0, "approved"),
        (6, 5, "Aetna", 4000.0, None, "denied"),
        (7, 6, "United", 900.0, 750.0, "approved"),
    ]
    conn.executemany("INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?)", claims)
    conn.commit()
    return conn


ADV_FACTORIES = {
    "saas": (
        ("adv_zero_nulls", build_saas_adv_zero_and_nulls),
        ("adv_fanout_orphans", build_saas_adv_fanout_and_orphans),
    ),
    "train": (
        ("adv_zero_nulls", build_saas_adv_zero_and_nulls),
        ("adv_fanout_orphans", build_saas_adv_fanout_and_orphans),
    ),
    "health": (
        ("adv_multiclaim_ties", build_health_adv_multiclaim_and_ties),
    ),
}


class CounterexampleVerifier(ExitStack):
    """Evaluates SQL against targeted adversarial DBs plus standard MultiDB seeds.

    When shaped=True (for GRPO training), executable queries that pass some
    fixtures but fail others receive graded partial reward in [0.4, 0.7]
    instead of a flat 0.4, reducing zero-variance reward groups.
    """

    def __init__(self, suite: str, include_seeds: bool = True, shaped: bool = False):
        super().__init__()
        if suite not in ADV_FACTORIES:
            raise ValueError(f"Unknown suite: {suite}")
        self.suite = suite
        self.include_seeds = include_seeds
        self.shaped = shaped
        self.seeds = SEEDS[suite] if include_seeds else ()
        self.seed_factory = build_ood_database if suite == "health" else build_database
        self._adv_conns: dict[str, sqlite3.Connection] = {}
        self._seed_conns: dict[int, sqlite3.Connection] = {}

    @property
    def protocol(self) -> dict:
        return {
            "name": "counterexample_v1",
            "suite": self.suite,
            "adversarial": [name for name, _ in ADV_FACTORIES[self.suite]],
            "seeds": list(self.seeds),
            "shaped": self.shaped,
        }

    def _get_adv(self, name: str, builder) -> sqlite3.Connection:
        if name not in self._adv_conns:
            db = builder()
            self.callback(db.close)
            db.execute("PRAGMA query_only = ON")
            self._adv_conns[name] = db
        return self._adv_conns[name]

    def _get_seed(self, seed: int) -> sqlite3.Connection:
        if seed not in self._seed_conns:
            db = self.seed_factory(seed=seed)
            self.callback(db.close)
            db.execute("PRAGMA query_only = ON")
            self._seed_conns[seed] = db
        return self._seed_conns[seed]

    def score(self, task, completion: str) -> VerifyResult:
        if task.task_id.startswith("ood_") != (self.suite == "health"):
            raise ValueError(f"Wrong fixture suite for {task.task_id}")

        checks: list[tuple[str | int, sqlite3.Connection]] = [
            (name, self._get_adv(name, builder))
            for name, builder in ADV_FACTORIES[self.suite]
        ]
        for s in self.seeds:
            checks.append((s, self._get_seed(s)))

        if not self.shaped:
            last: VerifyResult | None = None
            for label, conn in checks:
                res = verify_completion(conn, task, completion)
                last = res
                if not res.exact_match:
                    if res.sql_safe and task.reference_sql:
                        return replace(res, failed_seed=label)
                    return res
                if task.expected_tool == "unanswerable":
                    return res
            assert last is not None
            return last

        # Shaped mode for GRPO: compute fraction of fixtures passed for executable SQL
        passed = 0
        first_fail: VerifyResult | None = None
        first_fail_label: str | int | None = None
        for label, conn in checks:
            res = verify_completion(conn, task, completion)
            if task.expected_tool == "unanswerable":
                return res
            if not res.sql_executed:
                return res
            if res.exact_match:
                passed += 1
            elif first_fail is None:
                first_fail = res
                first_fail_label = label

        if first_fail is None:
            return VerifyResult(1.0, True, True, True, True, "run_sql")

        frac = passed / len(checks)
        graded = round(0.4 + 0.3 * frac, 4)
        return replace(first_fail, reward=graded, failed_seed=first_fail_label)


class MultiSchemaRewardVerifier(ExitStack):
    """Unified shaped verifier for SaaS train (counterexample + 8 seeds) and synthetic schemas (3 seeds)."""

    SYNTH_SEEDS = (100, 101, 102)

    def __init__(self, shaped: bool = True):
        super().__init__()
        self.shaped = shaped
        self._saas: CounterexampleVerifier | None = None
        self._synth_conns: dict[tuple[str, int], sqlite3.Connection] = {}

    def _get_saas(self) -> CounterexampleVerifier:
        if self._saas is None:
            self._saas = self.enter_context(
                CounterexampleVerifier("train", include_seeds=True, shaped=self.shaped)
            )
        return self._saas

    def _get_synth(self, schema: str, seed: int) -> sqlite3.Connection:
        from opd_sql.synth_schemas import SCHEMA_BUILDERS

        key = (schema, seed)
        if key not in self._synth_conns:
            db = SCHEMA_BUILDERS[schema](seed=seed)
            self.callback(db.close)
            db.execute("PRAGMA query_only = ON")
            self._synth_conns[key] = db
        return self._synth_conns[key]

    def score(self, task, completion: str) -> VerifyResult:
        schema = getattr(task, "schema", None)
        if schema is None:
            return self._get_saas().score(task, completion)

        passed = 0
        first_fail: VerifyResult | None = None
        first_fail_seed: int | None = None
        for seed in self.SYNTH_SEEDS:
            res = verify_completion(self._get_synth(schema, seed), task, completion)
            if task.expected_tool == "unanswerable":
                return res
            if not res.sql_executed:
                return res
            if res.exact_match:
                passed += 1
            elif first_fail is None:
                first_fail = res
                first_fail_seed = seed

        if first_fail is None:
            return VerifyResult(1.0, True, True, True, True, "run_sql")

        if not self.shaped:
            return replace(first_fail, failed_seed=first_fail_seed)
        frac = passed / len(self.SYNTH_SEEDS)
        graded = round(0.4 + 0.3 * frac, 4)
        return replace(first_fail, reward=graded, failed_seed=first_fail_seed)
