"""Deterministic enterprise SaaS/CRM/Billing SQLite database for verifiable SQL tool-calling."""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta

SCHEMA_SQL = """
CREATE TABLE plans (
    plan_id INTEGER PRIMARY KEY,
    plan_name TEXT NOT NULL UNIQUE,
    monthly_price_usd REAL NOT NULL,
    included_seats INTEGER NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('starter', 'growth', 'enterprise'))
);

CREATE TABLE accounts (
    account_id INTEGER PRIMARY KEY,
    company_name TEXT NOT NULL,
    industry TEXT NOT NULL,
    region TEXT NOT NULL CHECK (region IN ('NA', 'EMEA', 'APAC')),
    plan_id INTEGER NOT NULL REFERENCES plans(plan_id),
    seats INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'churned', 'trial')),
    created_date TEXT NOT NULL,
    csm_owner TEXT
);

CREATE TABLE invoices (
    invoice_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    billing_month TEXT NOT NULL,
    amount_usd REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('paid', 'overdue', 'void')),
    paid_date TEXT
);

CREATE TABLE support_tickets (
    ticket_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    created_date TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'urgent')),
    category TEXT NOT NULL CHECK (category IN ('billing', 'bug', 'integration', 'security', 'onboarding')),
    status TEXT NOT NULL CHECK (status IN ('open', 'closed', 'escalated')),
    resolution_hours REAL
);

CREATE TABLE usage_events (
    event_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    event_month TEXT NOT NULL,
    api_calls INTEGER NOT NULL,
    active_users INTEGER NOT NULL,
    error_count INTEGER NOT NULL
);
"""

SCHEMA_PROMPT = """Database schema (SQLite):
- plans(plan_id, plan_name, monthly_price_usd, included_seats, tier) -- tier in ('starter','growth','enterprise')
- accounts(account_id, company_name, industry, region, plan_id, seats, status, created_date, csm_owner) -- region in ('NA','EMEA','APAC'), status in ('active','churned','trial'), created_date is 'YYYY-MM-DD'
- invoices(invoice_id, account_id, billing_month, amount_usd, status, paid_date) -- billing_month is 'YYYY-MM', status in ('paid','overdue','void')
- support_tickets(ticket_id, account_id, created_date, priority, category, status, resolution_hours) -- priority in ('low','medium','high','urgent'), status in ('open','closed','escalated'), resolution_hours is NULL if open
- usage_events(event_id, account_id, event_month, api_calls, active_users, error_count) -- event_month is 'YYYY-MM'
"""

SYSTEM_PROMPT = (
    "You are an enterprise analytics SQL assistant.\n"
    "The database contains historical SaaS records through 2026-12 (including billing_month and event_month from 2026-07 to 2026-12).\n"
    "Given a business question and the SQLite schema below, reply with ONLY a single JSON object and no extra text.\n"
    "If the question can be answered from the schema, return:\n"
    '{"tool": "run_sql", "sql": "<valid read-only SQLite SELECT query>"}\n'
    "If the question asks for a column or table that does not exist in the schema (for example NPS score, employee salary, or email address), return:\n"
    '{"tool": "unanswerable", "reason": "<short reason>"}\n\n'
    + SCHEMA_PROMPT
)


def build_database(path: str = ":memory:", seed: int = 42) -> sqlite3.Connection:
    """Create and populate the deterministic enterprise SQLite database."""
    rng = random.Random(seed)
    conn = sqlite3.connect(path)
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
    csms = ["Alice", "Ben", "Chloe", "David", None]
    statuses = ["active", "active", "active", "churned", "trial"]

    accounts = []
    base_date = date(2025, 1, 1)
    for i in range(1, 61):
        plan_id = rng.choices([1, 2, 3, 4], weights=[25, 35, 25, 15])[0]
        seats_range = {1: (2, 10), 2: (10, 40), 3: (50, 150), 4: (150, 600)}[plan_id]
        seats = rng.randint(*seats_range)
        created = base_date + timedelta(days=rng.randint(0, 650))
        accounts.append(
            (
                i,
                f"Acme_{i:02d}",
                rng.choice(industries),
                rng.choice(regions),
                plan_id,
                seats,
                rng.choice(statuses),
                created.isoformat(),
                rng.choice(csms),
            )
        )
    conn.executemany("INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", accounts)

    months = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    plan_price = {p[0]: p[2] for p in plans}
    invoices = []
    inv_id = 1
    for acc in accounts:
        acc_id, _, _, _, plan_id, seats, acc_status, _, _ = acc
        if acc_status == "trial":
            continue
        for m in months:
            if acc_status == "churned" and m >= "2026-11":
                continue
            overage = max(0, seats - plans[plan_id - 1][3]) * 12.0
            amount = round(plan_price[plan_id] + overage, 2)
            inv_status = rng.choices(["paid", "overdue", "void"], weights=[80, 15, 5])[0]
            paid_date = f"{m}-{rng.randint(5, 25):02d}" if inv_status == "paid" else None
            invoices.append((inv_id, acc_id, m, amount, inv_status, paid_date))
            inv_id += 1
    conn.executemany("INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?)", invoices)

    priorities = ["low", "medium", "high", "urgent"]
    categories = ["billing", "bug", "integration", "security", "onboarding"]
    t_statuses = ["open", "closed", "closed", "escalated"]
    tickets = []
    for tid in range(1, 241):
        acc_id = rng.randint(1, 60)
        created = date(2026, 7, 1) + timedelta(days=rng.randint(0, 175))
        t_status = rng.choice(t_statuses)
        res_hours = None if t_status == "open" else round(rng.uniform(1.5, 96.0), 1)
        tickets.append(
            (
                tid,
                acc_id,
                created.isoformat(),
                rng.choices(priorities, weights=[30, 35, 25, 10])[0],
                rng.choice(categories),
                t_status,
                res_hours,
            )
        )
    conn.executemany("INSERT INTO support_tickets VALUES (?, ?, ?, ?, ?, ?, ?)", tickets)

    usage = []
    ev_id = 1
    for acc in accounts:
        acc_id, _, _, _, plan_id, seats, _, _, _ = acc
        scale = {1: 500, 2: 3000, 3: 15000, 4: 60000}[plan_id]
        for m in months:
            calls = int(scale * rng.uniform(0.6, 1.8))
            active_u = max(1, min(seats, int(seats * rng.uniform(0.3, 1.0))))
            errs = int(calls * rng.uniform(0.001, 0.04))
            usage.append((ev_id, acc_id, m, calls, active_u, errs))
            ev_id += 1
    conn.executemany("INSERT INTO usage_events VALUES (?, ?, ?, ?, ?, ?)", usage)

    conn.commit()
    return conn
