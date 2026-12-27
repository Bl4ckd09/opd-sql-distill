"""Deterministic enterprise SQL + JSON tool-calling dataset with train/eval splits."""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from opd_sql.db import SYSTEM_PROMPT


@dataclass(frozen=True)
class Task:
    task_id: str
    split: str  # "train" | "eval"
    tier: str  # "filter" | "aggregate" | "join" | "analytics" | "unanswerable"
    question: str
    expected_tool: str  # "run_sql" | "unanswerable"
    reference_sql: str | None
    order_sensitive: bool = False

    def to_messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self.question},
        ]

    def reference_completion(self) -> str:
        if self.expected_tool == "unanswerable":
            return json.dumps(
                {"tool": "unanswerable", "reason": "Requested field is not in the database schema."}
            )
        return json.dumps({"tool": "run_sql", "sql": self.reference_sql})


def _generate_all_tasks() -> list[Task]:
    tasks: list[Task] = []
    idx = 0

    def add(
        tier: str,
        question: str,
        sql: str | None,
        expected_tool: str = "run_sql",
        order_sensitive: bool = False,
    ) -> None:
        nonlocal idx
        idx += 1
        tasks.append(
            Task(
                task_id=f"sql_{idx:03d}",
                split="train",  # reassigned deterministically below
                tier=tier,
                question=question,
                expected_tool=expected_tool,
                reference_sql=sql,
                order_sensitive=order_sensitive,
            )
        )

    industries = ["Fintech", "Healthcare", "Logistics", "Retail", "SaaS", "Manufacturing"]
    regions = ["NA", "EMEA", "APAC"]
    statuses = ["active", "churned", "trial"]
    months = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    priorities = ["low", "medium", "high", "urgent"]
    categories = ["billing", "bug", "integration", "security", "onboarding"]
    csms = ["Alice", "Ben", "Chloe", "David"]
    tiers_list = ["starter", "growth", "enterprise"]

    # Tier 1: Single-table filters (42 tasks)
    for reg in regions:
        for st in statuses:
            add(
                "filter",
                f"How many {st} accounts are in the {reg} region?",
                f"SELECT COUNT(*) FROM accounts WHERE status = '{st}' AND region = '{reg}'",
            )
    for ind in industries:
        add(
            "filter",
            f"List the company names of active {ind} accounts.",
            f"SELECT company_name FROM accounts WHERE status = 'active' AND industry = '{ind}'",
        )
        add(
            "filter",
            f"How many total seats do {ind} accounts have?",
            f"SELECT SUM(seats) FROM accounts WHERE industry = '{ind}'",
        )
    for csm in csms:
        add(
            "filter",
            f"How many active accounts are managed by CSM {csm}?",
            f"SELECT COUNT(*) FROM accounts WHERE status = 'active' AND csm_owner = '{csm}'",
        )
    add(
        "filter",
        "How many active accounts have no assigned CSM owner?",
        "SELECT COUNT(*) FROM accounts WHERE status = 'active' AND csm_owner IS NULL",
    )
    for p in priorities:
        add(
            "filter",
            f"How many open support tickets have {p} priority?",
            f"SELECT COUNT(*) FROM support_tickets WHERE status = 'open' AND priority = '{p}'",
        )
    for m in months:
        add(
            "filter",
            f"How many invoices were overdue in {m}?",
            f"SELECT COUNT(*) FROM invoices WHERE status = 'overdue' AND billing_month = '{m}'",
        )
    for cat in categories:
        add(
            "filter",
            f"How many escalated tickets are in the {cat} category?",
            f"SELECT COUNT(*) FROM support_tickets WHERE status = 'escalated' AND category = '{cat}'",
        )
    add(
        "filter",
        "List company names of accounts created on or after 2026-06-01.",
        "SELECT company_name FROM accounts WHERE created_date >= '2026-06-01'",
    )
    add(
        "filter",
        "How many accounts have more than 100 seats?",
        "SELECT COUNT(*) FROM accounts WHERE seats > 100",
    )

    # Tier 2: Group-by and aggregations (46 tasks)
    add(
        "aggregate",
        "Return the number of accounts in each region.",
        "SELECT region, COUNT(*) FROM accounts GROUP BY region",
    )
    add(
        "aggregate",
        "Return total seats per industry for active accounts.",
        "SELECT industry, SUM(seats) FROM accounts WHERE status = 'active' GROUP BY industry",
    )
    for m in months:
        add(
            "aggregate",
            f"What is the total paid invoice revenue in {m}?",
            f"SELECT ROUND(SUM(amount_usd), 2) FROM invoices WHERE status = 'paid' AND billing_month = '{m}'",
        )
        add(
            "aggregate",
            f"What is the total overdue invoice amount in {m}?",
            f"SELECT ROUND(COALESCE(SUM(amount_usd), 0), 2) FROM invoices WHERE status = 'overdue' AND billing_month = '{m}'",
        )
        add(
            "aggregate",
            f"What is the total number of API calls across all accounts in {m}?",
            f"SELECT SUM(api_calls) FROM usage_events WHERE event_month = '{m}'",
        )
        add(
            "aggregate",
            f"What is the average number of active users per account in {m}?",
            f"SELECT ROUND(AVG(active_users), 2) FROM usage_events WHERE event_month = '{m}'",
        )
    for cat in categories:
        add(
            "aggregate",
            f"What is the average resolution hours for closed {cat} tickets?",
            f"SELECT ROUND(AVG(resolution_hours), 2) FROM support_tickets WHERE status = 'closed' AND category = '{cat}'",
        )
    for p in priorities:
        add(
            "aggregate",
            f"What is the maximum resolution hours for {p} priority tickets that have a resolution time?",
            f"SELECT MAX(resolution_hours) FROM support_tickets WHERE priority = '{p}' AND resolution_hours IS NOT NULL",
        )
    add(
        "aggregate",
        "Return paid invoice revenue by billing month.",
        "SELECT billing_month, ROUND(SUM(amount_usd), 2) FROM invoices WHERE status = 'paid' GROUP BY billing_month",
    )
    add(
        "aggregate",
        "Return ticket count by priority and status.",
        "SELECT priority, status, COUNT(*) FROM support_tickets GROUP BY priority, status",
    )
    add(
        "aggregate",
        "Return total API calls and total error count by event month.",
        "SELECT event_month, SUM(api_calls), SUM(error_count) FROM usage_events GROUP BY event_month",
    )
    add(
        "aggregate",
        "Which CSM owner manages the most active accounts? Return the csm_owner and count.",
        "SELECT csm_owner, COUNT(*) AS cnt FROM accounts WHERE status = 'active' AND csm_owner IS NOT NULL GROUP BY csm_owner ORDER BY cnt DESC, csm_owner ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "aggregate",
        "Which billing month had the highest total paid revenue? Return billing_month and total.",
        "SELECT billing_month, ROUND(SUM(amount_usd), 2) AS rev FROM invoices WHERE status = 'paid' GROUP BY billing_month ORDER BY rev DESC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "aggregate",
        "Which support ticket category has the most open tickets? Return category and count.",
        "SELECT category, COUNT(*) AS cnt FROM support_tickets WHERE status = 'open' GROUP BY category ORDER BY cnt DESC, category ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "aggregate",
        "List industries with at least 10 accounts along with their account count.",
        "SELECT industry, COUNT(*) FROM accounts GROUP BY industry HAVING COUNT(*) >= 10",
    )
    add(
        "aggregate",
        "Return average seats per status across all accounts.",
        "SELECT status, ROUND(AVG(seats), 2) FROM accounts GROUP BY status",
    )
    add(
        "aggregate",
        "How many distinct accounts had at least one overdue invoice in 2026-12?",
        "SELECT COUNT(DISTINCT account_id) FROM invoices WHERE status = 'overdue' AND billing_month = '2026-12'",
    )
    add(
        "aggregate",
        "How many distinct accounts filed an urgent ticket?",
        "SELECT COUNT(DISTINCT account_id) FROM support_tickets WHERE priority = 'urgent'",
    )
    add(
        "aggregate",
        "Return the count of invoices by status.",
        "SELECT status, COUNT(*) FROM invoices GROUP BY status",
    )
    add(
        "aggregate",
        "Return average resolution hours by ticket category for non-null resolution times.",
        "SELECT category, ROUND(AVG(resolution_hours), 2) FROM support_tickets WHERE resolution_hours IS NOT NULL GROUP BY category",
    )

    # Tier 3: Multi-table joins (52 tasks)
    for t in tiers_list:
        add(
            "join",
            f"How many active accounts are on a {t} tier plan?",
            f"SELECT COUNT(*) FROM accounts a JOIN plans p ON a.plan_id = p.plan_id WHERE a.status = 'active' AND p.tier = '{t}'",
        )
        add(
            "join",
            f"What is the total paid revenue from {t} tier accounts?",
            f"SELECT ROUND(SUM(i.amount_usd), 2) FROM invoices i JOIN accounts a ON i.account_id = a.account_id JOIN plans p ON a.plan_id = p.plan_id WHERE i.status = 'paid' AND p.tier = '{t}'",
        )
        add(
            "join",
            f"How many open support tickets belong to {t} tier accounts?",
            f"SELECT COUNT(*) FROM support_tickets s JOIN accounts a ON s.account_id = a.account_id JOIN plans p ON a.plan_id = p.plan_id WHERE s.status = 'open' AND p.tier = '{t}'",
        )
    for reg in regions:
        add(
            "join",
            f"What is the total paid invoice revenue in the {reg} region?",
            f"SELECT ROUND(SUM(i.amount_usd), 2) FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE i.status = 'paid' AND a.region = '{reg}'",
        )
        add(
            "join",
            f"What is the total overdue invoice amount in the {reg} region?",
            f"SELECT ROUND(COALESCE(SUM(i.amount_usd), 0), 2) FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE i.status = 'overdue' AND a.region = '{reg}'",
        )
        add(
            "join",
            f"How many urgent support tickets came from {reg} accounts?",
            f"SELECT COUNT(*) FROM support_tickets s JOIN accounts a ON s.account_id = a.account_id WHERE s.priority = 'urgent' AND a.region = '{reg}'",
        )
        add(
            "join",
            f"What were total API calls from {reg} accounts in 2026-12?",
            f"SELECT SUM(u.api_calls) FROM usage_events u JOIN accounts a ON u.account_id = a.account_id WHERE a.region = '{reg}' AND u.event_month = '2026-12'",
        )
    for ind in industries:
        add(
            "join",
            f"What is the total paid revenue from {ind} accounts?",
            f"SELECT ROUND(SUM(i.amount_usd), 2) FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE i.status = 'paid' AND a.industry = '{ind}'",
        )
        add(
            "join",
            f"How many escalated support tickets came from {ind} accounts?",
            f"SELECT COUNT(*) FROM support_tickets s JOIN accounts a ON s.account_id = a.account_id WHERE s.status = 'escalated' AND a.industry = '{ind}'",
        )
        add(
            "join",
            f"What was the total error count for {ind} accounts in 2026-11?",
            f"SELECT SUM(u.error_count) FROM usage_events u JOIN accounts a ON u.account_id = a.account_id WHERE a.industry = '{ind}' AND u.event_month = '2026-11'",
        )
    for csm in csms:
        add(
            "join",
            f"What is the total paid revenue from accounts owned by {csm}?",
            f"SELECT ROUND(SUM(i.amount_usd), 2) FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE i.status = 'paid' AND a.csm_owner = '{csm}'",
        )
        add(
            "join",
            f"How many open or escalated tickets exist for accounts managed by {csm}?",
            f"SELECT COUNT(*) FROM support_tickets s JOIN accounts a ON s.account_id = a.account_id WHERE s.status IN ('open', 'escalated') AND a.csm_owner = '{csm}'",
        )
    add(
        "join",
        "Return paid invoice revenue by plan tier.",
        "SELECT p.tier, ROUND(SUM(i.amount_usd), 2) FROM invoices i JOIN accounts a ON i.account_id = a.account_id JOIN plans p ON a.plan_id = p.plan_id WHERE i.status = 'paid' GROUP BY p.tier",
    )
    add(
        "join",
        "Return paid invoice revenue by region.",
        "SELECT a.region, ROUND(SUM(i.amount_usd), 2) FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE i.status = 'paid' GROUP BY a.region",
    )
    add(
        "join",
        "Return average resolution hours by plan tier for closed tickets.",
        "SELECT p.tier, ROUND(AVG(s.resolution_hours), 2) FROM support_tickets s JOIN accounts a ON s.account_id = a.account_id JOIN plans p ON a.plan_id = p.plan_id WHERE s.status = 'closed' GROUP BY p.tier",
    )
    add(
        "join",
        "List active accounts whose seats exceed their plan's included_seats.",
        "SELECT a.company_name FROM accounts a JOIN plans p ON a.plan_id = p.plan_id WHERE a.status = 'active' AND a.seats > p.included_seats",
    )
    add(
        "join",
        "How many active accounts are currently over their plan's included seat limit?",
        "SELECT COUNT(*) FROM accounts a JOIN plans p ON a.plan_id = p.plan_id WHERE a.status = 'active' AND a.seats > p.included_seats",
    )
    add(
        "join",
        "List top 5 accounts by total paid revenue. Return company_name and total paid revenue.",
        "SELECT a.company_name, ROUND(SUM(i.amount_usd), 2) AS rev FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE i.status = 'paid' GROUP BY a.account_id, a.company_name ORDER BY rev DESC, a.company_name ASC LIMIT 5",
        order_sensitive=True,
    )
    add(
        "join",
        "List top 5 accounts by total API calls in 2026-12. Return company_name and api_calls.",
        "SELECT a.company_name, u.api_calls FROM usage_events u JOIN accounts a ON u.account_id = a.account_id WHERE u.event_month = '2026-12' ORDER BY u.api_calls DESC, a.company_name ASC LIMIT 5",
        order_sensitive=True,
    )
    add(
        "join",
        "List top 3 industries by total overdue invoice amount. Return industry and overdue total.",
        "SELECT a.industry, ROUND(SUM(i.amount_usd), 2) AS overdue_total FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE i.status = 'overdue' GROUP BY a.industry ORDER BY overdue_total DESC, a.industry ASC LIMIT 3",
        order_sensitive=True,
    )
    add(
        "join",
        "Return total API calls per plan name for 2026-12.",
        "SELECT p.plan_name, SUM(u.api_calls) FROM usage_events u JOIN accounts a ON u.account_id = a.account_id JOIN plans p ON a.plan_id = p.plan_id WHERE u.event_month = '2026-12' GROUP BY p.plan_name",
    )
    add(
        "join",
        "Which region had the highest total error count across all months? Return region and error count.",
        "SELECT a.region, SUM(u.error_count) AS errs FROM usage_events u JOIN accounts a ON u.account_id = a.account_id GROUP BY a.region ORDER BY errs DESC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "join",
        "List company names of active accounts that have at least one overdue invoice.",
        "SELECT DISTINCT a.company_name FROM accounts a JOIN invoices i ON a.account_id = i.account_id WHERE a.status = 'active' AND i.status = 'overdue'",
    )

    # Tier 4: Analytics / CTE / Ratios / Subqueries (40 tasks)
    add(
        "analytics",
        "List company names of active accounts with zero support tickets.",
        "SELECT a.company_name FROM accounts a LEFT JOIN support_tickets s ON a.account_id = s.account_id WHERE a.status = 'active' AND s.ticket_id IS NULL",
    )
    add(
        "analytics",
        "How many active accounts have never filed an urgent ticket?",
        "SELECT COUNT(*) FROM accounts WHERE status = 'active' AND account_id NOT IN (SELECT account_id FROM support_tickets WHERE priority = 'urgent')",
    )
    add(
        "analytics",
        "What percentage of all invoices are paid? Round to 2 decimal places.",
        "SELECT ROUND(100.0 * SUM(CASE WHEN status = 'paid' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM invoices",
    )
    add(
        "analytics",
        "What percentage of support tickets are currently open? Round to 2 decimal places.",
        "SELECT ROUND(100.0 * SUM(CASE WHEN status = 'open' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM support_tickets",
    )
    add(
        "analytics",
        "For each region, compute the error rate (100.0 * total error_count / total api_calls) in 2026-12 rounded to 4 decimal places.",
        "SELECT a.region, ROUND(100.0 * SUM(u.error_count) / SUM(u.api_calls), 4) FROM usage_events u JOIN accounts a ON u.account_id = a.account_id WHERE u.event_month = '2026-12' GROUP BY a.region",
    )
    for m in months:
        add(
            "analytics",
            f"What was the overall API error rate percentage (100.0 * error_count / api_calls) in {m}, rounded to 4 decimal places?",
            f"SELECT ROUND(100.0 * SUM(error_count) / SUM(api_calls), 4) FROM usage_events WHERE event_month = '{m}'",
        )
    for reg in regions:
        add(
            "analytics",
            f"What percentage of accounts in {reg} are churned? Round to 2 decimal places.",
            f"SELECT ROUND(100.0 * SUM(CASE WHEN status = 'churned' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM accounts WHERE region = '{reg}'",
        )
    for t in tiers_list:
        add(
            "analytics",
            f"What is the average seat utilization percentage (100.0 * active_users / seats) in 2026-12 for {t} tier accounts, rounded to 2 decimal places?",
            f"SELECT ROUND(AVG(100.0 * u.active_users / a.seats), 2) FROM usage_events u JOIN accounts a ON u.account_id = a.account_id JOIN plans p ON a.plan_id = p.plan_id WHERE u.event_month = '2026-12' AND p.tier = '{t}'",
        )
    add(
        "analytics",
        "List top 5 accounts by API error rate (error_count * 1.0 / api_calls) in 2026-12. Return company_name and rounded 4-decimal error rate.",
        "SELECT a.company_name, ROUND(1.0 * u.error_count / u.api_calls, 4) AS err_rate FROM usage_events u JOIN accounts a ON u.account_id = a.account_id WHERE u.event_month = '2026-12' ORDER BY err_rate DESC, a.company_name ASC LIMIT 5",
        order_sensitive=True,
    )
    add(
        "analytics",
        "How many active accounts had higher API calls in 2026-12 than in 2026-07?",
        "SELECT COUNT(*) FROM accounts a JOIN usage_events u1 ON a.account_id = u1.account_id AND u1.event_month = '2026-07' JOIN usage_events u2 ON a.account_id = u2.account_id AND u2.event_month = '2026-12' WHERE a.status = 'active' AND u2.api_calls > u1.api_calls",
    )
    add(
        "analytics",
        "List active accounts whose total paid revenue exceeds the average total paid revenue across all accounts with paid invoices.",
        "WITH acc_rev AS (SELECT account_id, SUM(amount_usd) AS rev FROM invoices WHERE status = 'paid' GROUP BY account_id) SELECT a.company_name FROM accounts a JOIN acc_rev r ON a.account_id = r.account_id WHERE a.status = 'active' AND r.rev > (SELECT AVG(rev) FROM acc_rev)",
    )
    add(
        "analytics",
        "For each billing month, return the percentage of invoices that were overdue, rounded to 2 decimal places.",
        "SELECT billing_month, ROUND(100.0 * SUM(CASE WHEN status = 'overdue' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM invoices GROUP BY billing_month",
    )
    add(
        "analytics",
        "Return the difference between total paid revenue in 2026-12 and 2026-07, rounded to 2 decimal places.",
        "SELECT ROUND((SELECT SUM(amount_usd) FROM invoices WHERE status = 'paid' AND billing_month = '2026-12') - (SELECT SUM(amount_usd) FROM invoices WHERE status = 'paid' AND billing_month = '2026-07'), 2)",
    )
    add(
        "analytics",
        "Which industry has the highest average paid invoice amount? Return industry and rounded 2-decimal average.",
        "SELECT a.industry, ROUND(AVG(i.amount_usd), 2) AS avg_amt FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE i.status = 'paid' GROUP BY a.industry ORDER BY avg_amt DESC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "analytics",
        "Which plan tier has the highest churn rate (percentage of accounts churned)? Return tier and churn rate rounded to 2 decimal places.",
        "SELECT p.tier, ROUND(100.0 * SUM(CASE WHEN a.status = 'churned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_pct FROM accounts a JOIN plans p ON a.plan_id = p.plan_id GROUP BY p.tier ORDER BY churn_pct DESC, p.tier ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "analytics",
        "How many accounts have both an overdue invoice and at least one open or escalated support ticket?",
        "SELECT COUNT(DISTINCT i.account_id) FROM invoices i JOIN support_tickets s ON i.account_id = s.account_id WHERE i.status = 'overdue' AND s.status IN ('open', 'escalated')",
    )
    add(
        "analytics",
        "Return the total overage seats (seats minus included_seats, floored at 0) across all active accounts.",
        "SELECT SUM(CASE WHEN a.seats > p.included_seats THEN a.seats - p.included_seats ELSE 0 END) FROM accounts a JOIN plans p ON a.plan_id = p.plan_id WHERE a.status = 'active'",
    )
    add(
        "analytics",
        "For each CSM owner (excluding NULL), return their total paid revenue and open ticket count.",
        "WITH rev AS (SELECT a.csm_owner, ROUND(SUM(i.amount_usd), 2) AS paid_rev FROM accounts a JOIN invoices i ON a.account_id = i.account_id WHERE i.status = 'paid' AND a.csm_owner IS NOT NULL GROUP BY a.csm_owner), tix AS (SELECT a.csm_owner, COUNT(*) AS open_tix FROM accounts a JOIN support_tickets s ON a.account_id = s.account_id WHERE s.status = 'open' AND a.csm_owner IS NOT NULL GROUP BY a.csm_owner) SELECT r.csm_owner, r.paid_rev, COALESCE(t.open_tix, 0) FROM rev r LEFT JOIN tix t ON r.csm_owner = t.csm_owner",
    )
    add(
        "analytics",
        "List accounts that had more than 50000 API calls in 2026-12 and filed at least 2 tickets total.",
        "SELECT a.company_name FROM accounts a JOIN usage_events u ON a.account_id = u.account_id WHERE u.event_month = '2026-12' AND u.api_calls > 50000 AND (SELECT COUNT(*) FROM support_tickets s WHERE s.account_id = a.account_id) >= 2",
    )
    add(
        "analytics",
        "What is the total paid revenue from churned accounts before they churned?",
        "SELECT ROUND(SUM(i.amount_usd), 2) FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE a.status = 'churned' AND i.status = 'paid'",
    )
    add(
        "analytics",
        "Return the ratio of active_users to seats for each region in 2026-12 (SUM(active_users) * 1.0 / SUM(seats)), rounded to 3 decimal places.",
        "SELECT a.region, ROUND(1.0 * SUM(u.active_users) / SUM(a.seats), 3) FROM usage_events u JOIN accounts a ON u.account_id = a.account_id WHERE u.event_month = '2026-12' GROUP BY a.region",
    )
    add(
        "analytics",
        "List the top 3 accounts by number of support tickets. Return company_name and ticket count.",
        "SELECT a.company_name, COUNT(*) AS cnt FROM support_tickets s JOIN accounts a ON s.account_id = a.account_id GROUP BY a.account_id, a.company_name ORDER BY cnt DESC, a.company_name ASC LIMIT 3",
        order_sensitive=True,
    )
    add(
        "analytics",
        "What is the average number of tickets per active account (including active accounts with 0 tickets), rounded to 2 decimal places?",
        "SELECT ROUND(1.0 * (SELECT COUNT(*) FROM support_tickets s JOIN accounts a ON s.account_id = a.account_id WHERE a.status = 'active') / (SELECT COUNT(*) FROM accounts WHERE status = 'active'), 2)",
    )
    add(
        "analytics",
        "How many invoices have an amount strictly greater than the monthly_price_usd of their account's plan?",
        "SELECT COUNT(*) FROM invoices i JOIN accounts a ON i.account_id = a.account_id JOIN plans p ON a.plan_id = p.plan_id WHERE i.amount_usd > p.monthly_price_usd",
    )
    add(
        "analytics",
        "Return the total voided invoice amount by plan tier.",
        "SELECT p.tier, ROUND(COALESCE(SUM(i.amount_usd), 0), 2) FROM invoices i JOIN accounts a ON i.account_id = a.account_id JOIN plans p ON a.plan_id = p.plan_id WHERE i.status = 'void' GROUP BY p.tier",
    )
    add(
        "analytics",
        "List accounts with at least 3 overdue invoices. Return company_name and overdue invoice count.",
        "SELECT a.company_name, COUNT(*) FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE i.status = 'overdue' GROUP BY a.account_id, a.company_name HAVING COUNT(*) >= 3",
    )
    add(
        "analytics",
        "For each industry, return the count of active accounts and churned accounts.",
        "SELECT industry, SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END), SUM(CASE WHEN status = 'churned' THEN 1 ELSE 0 END) FROM accounts GROUP BY industry",
    )
    add(
        "analytics",
        "Which month had the lowest total API error count? Return event_month and total error_count.",
        "SELECT event_month, SUM(error_count) AS errs FROM usage_events GROUP BY event_month ORDER BY errs ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "analytics",
        "How many closed tickets took longer than 48 hours to resolve for enterprise tier accounts?",
        "SELECT COUNT(*) FROM support_tickets s JOIN accounts a ON s.account_id = a.account_id JOIN plans p ON a.plan_id = p.plan_id WHERE s.status = 'closed' AND s.resolution_hours > 48 AND p.tier = 'enterprise'",
    )
    add(
        "analytics",
        "Return the average monthly paid revenue per paying account in 2026-12, rounded to 2 decimal places.",
        "SELECT ROUND(SUM(amount_usd) / COUNT(DISTINCT account_id), 2) FROM invoices WHERE status = 'paid' AND billing_month = '2026-12'",
    )
    add(
        "analytics",
        "Which account had the highest single-month API calls across all months? Return company_name, event_month, and api_calls.",
        "SELECT a.company_name, u.event_month, u.api_calls FROM usage_events u JOIN accounts a ON u.account_id = a.account_id ORDER BY u.api_calls DESC, a.company_name ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "analytics",
        "Return total paid revenue for accounts created in 2026.",
        "SELECT ROUND(SUM(i.amount_usd), 2) FROM invoices i JOIN accounts a ON i.account_id = a.account_id WHERE i.status = 'paid' AND a.created_date >= '2026-01-01'",
    )
    add(
        "analytics",
        "How many active accounts have average monthly API calls above 10000?",
        "SELECT COUNT(*) FROM (SELECT u.account_id FROM usage_events u JOIN accounts a ON u.account_id = a.account_id WHERE a.status = 'active' GROUP BY u.account_id HAVING AVG(u.api_calls) > 10000)",
    )
    add(
        "analytics",
        "Return the median-style midpoint check: min and max paid invoice amount in 2026-12.",
        "SELECT MIN(amount_usd), MAX(amount_usd) FROM invoices WHERE status = 'paid' AND billing_month = '2026-12'",
    )
    add(
        "analytics",
        "List CSM owners whose active accounts average more than 80 seats.",
        "SELECT csm_owner FROM accounts WHERE status = 'active' AND csm_owner IS NOT NULL GROUP BY csm_owner HAVING AVG(seats) > 80",
    )

    # Tier 5: Unanswerable / schema guard (28 tasks)
    unanswerable_qs = [
        "What is the average NPS score for enterprise accounts?",
        "List the email addresses of all churned accounts.",
        "Which sales rep closed the most revenue in 2026-12?",
        "What is the average salary of CSM owners?",
        "Show the customer satisfaction (CSAT) score by support ticket category.",
        "Which accounts signed a multi-year contract with auto-renewal enabled?",
        "List the phone numbers for accounts with overdue invoices.",
        "What is the AWS cloud hosting cost per account in 2026-12?",
        "Which marketing campaign brought in the most Fintech accounts?",
        "Return the median latency in milliseconds for API calls by region.",
        "List the Slack channel IDs for escalated support tickets.",
        "How many accounts have SSO enabled?",
        "What is the credit card expiration date for overdue accounts?",
        "Which accounts have SOC2 compliance add-ons?",
        "Return the ARR expansion delta by sales territory manager.",
        "What is the average time to first response in minutes for urgent tickets?",
        "List the GitHub repos linked to each SaaS account.",
        "Which accounts came from outbound cold email vs inbound SEO?",
        "What is the gross margin percentage per plan tier?",
        "List the billing street address for all EMEA accounts.",
        "Which support engineer resolved the most security tickets?",
        "What is the churn reason code distribution for churned accounts?",
        "Return the daily active users (DAU) on 2026-12-25.",
        "Which accounts have custom SLA penalty clauses in their MSA?",
        "What is the employee headcount of each customer company?",
        "Show the discount percentage applied to each invoice.",
        "Which feature flag is enabled for the most enterprise accounts?",
        "What is the average deal cycle length in days by industry?",
    ]
    for q in unanswerable_qs:
        add("unanswerable", q, None, expected_tool="unanswerable")

    # Keep all literal variants of a query together. Refusals have no SQL.
    groups: dict[str, list[Task]] = {}
    for task in tasks:
        text = " ".join((task.reference_sql or task.question).casefold().split())
        shape = re.sub(r"'(?:''|[^'])*'|\b\d+(?:\.\d+)?\b", "?", text)
        groups.setdefault(shape, []).append(task)

    # Subset sum picks the nearest attainable quarter without splitting a family.
    rng = random.Random(2026)
    holdout: set[str] = set()
    for tier in sorted({task.tier for task in tasks}):
        families = [key for key, rows in groups.items() if rows[0].tier == tier]
        rng.shuffle(families)
        target = round(sum(len(groups[key]) for key in families) / 4)
        choices: dict[int, tuple[str, ...]] = {0: ()}
        for key in families:
            for count, keys in list(choices.items()):
                choices.setdefault(count + len(groups[key]), (*keys, key))
        best = min(choices, key=lambda count: abs(count - target))
        for key in choices[best]:
            holdout.update(task.task_id for task in groups[key])
    return [replace(t, split="eval" if t.task_id in holdout else "train") for t in tasks]


ALL_TASKS = _generate_all_tasks()


def get_tasks(split: str | None = None) -> list[Task]:
    if split is None:
        return list(ALL_TASKS)
    return [t for t in ALL_TASKS if t.split == split]


def export_jsonl(out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    eval_path = out / "eval.jsonl"
    for split, path in [("train", train_path), ("eval", eval_path)]:
        with path.open("w") as f:
            for t in get_tasks(split):
                f.write(json.dumps(asdict(t)) + "\n")
    return train_path, eval_path
