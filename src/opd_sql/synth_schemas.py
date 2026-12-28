"""Multi-schema synthetic SQL training suites (E-commerce, Logistics, HR).

Zero table overlap with SaaS (db.py) or Healthcare OOD (ood_db.py).
Designed with minimal pairs targeting common 3B failure modes:
- all vs filtered queries (avoiding unasked status/active filters)
- zero-event rate denominators (avoiding error_count > 0 filters)
- 1-hop and 2-hop column ownership (avoiding LIKE on name columns)
- hard schema-grounded refusals (missing columns and entity links)
"""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class SynthTask:
    task_id: str
    schema: str  # "ecom" | "logistics" | "hr"
    tier: str  # "filter" | "aggregate" | "join" | "analytics" | "unanswerable"
    question: str
    expected_tool: str  # "run_sql" | "unanswerable"
    reference_sql: str | None
    system_prompt: str
    order_sensitive: bool = False

    def to_messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.question},
        ]

    def reference_completion(self) -> str:
        if self.expected_tool == "unanswerable":
            return json.dumps(
                {"tool": "unanswerable", "reason": "Requested field is not in the database schema."}
            )
        return json.dumps({"tool": "run_sql", "sql": self.reference_sql})


# ---------------------------------------------------------------------------
# Schema 1: E-commerce / Orders
# ---------------------------------------------------------------------------

ECOM_SCHEMA_SQL = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    segment TEXT NOT NULL CHECK (segment IN ('consumer', 'smb', 'corporate')),
    country TEXT NOT NULL CHECK (country IN ('US', 'UK', 'DE', 'JP')),
    signup_date TEXT NOT NULL,
    loyalty_status TEXT NOT NULL CHECK (loyalty_status IN ('active', 'inactive', 'vip'))
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    sku_name TEXT NOT NULL,
    department TEXT NOT NULL CHECK (department IN ('electronics', 'apparel', 'home', 'books', 'sports')),
    unit_price_usd REAL NOT NULL,
    stock_qty INTEGER NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_month TEXT NOT NULL,
    total_usd REAL NOT NULL,
    order_status TEXT NOT NULL CHECK (order_status IN ('completed', 'cancelled', 'returned'))
);

CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    qty INTEGER NOT NULL,
    line_total_usd REAL NOT NULL
);

CREATE TABLE shipments (
    shipment_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    carrier TEXT NOT NULL CHECK (carrier IN ('FedEx', 'UPS', 'DHL', 'USPS')),
    ship_month TEXT NOT NULL,
    packages_sent INTEGER NOT NULL,
    damaged_count INTEGER NOT NULL,
    transit_days REAL
);
"""

ECOM_SCHEMA_PROMPT = """Database schema (SQLite):
- customers(customer_id, full_name, segment, country, signup_date, loyalty_status) -- segment in ('consumer','smb','corporate'), country in ('US','UK','DE','JP'), signup_date is 'YYYY-MM-DD', loyalty_status in ('active','inactive','vip')
- products(product_id, sku_name, department, unit_price_usd, stock_qty) -- department in ('electronics','apparel','home','books','sports')
- orders(order_id, customer_id, order_month, total_usd, order_status) -- order_month is 'YYYY-MM', order_status in ('completed','cancelled','returned')
- order_items(item_id, order_id, product_id, qty, line_total_usd)
- shipments(shipment_id, order_id, carrier, ship_month, packages_sent, damaged_count, transit_days) -- carrier in ('FedEx','UPS','DHL','USPS'), ship_month is 'YYYY-MM', transit_days is NULL if not delivered
"""

ECOM_SYSTEM_PROMPT = (
    "You are an enterprise analytics SQL assistant.\n"
    "The database contains historical e-commerce records through 2026-12 (order_month and ship_month from 2026-07 to 2026-12).\n"
    "Given a business question and the SQLite schema below, reply with ONLY a single JSON object and no extra text.\n"
    "If the question can be answered from the schema, return:\n"
    '{"tool": "run_sql", "sql": "<valid read-only SQLite SELECT query>"}\n'
    "If the question asks for a column or table that does not exist in the schema (for example customer email, product cost, or promo code), return:\n"
    '{"tool": "unanswerable", "reason": "<short reason>"}\n\n'
    + ECOM_SCHEMA_PROMPT
)


def build_ecom_database(seed: int = 100) -> sqlite3.Connection:
    rng = random.Random(seed)
    conn = sqlite3.connect(":memory:")
    conn.executescript(ECOM_SCHEMA_SQL)

    segments = ["consumer", "smb", "corporate"]
    countries = ["US", "UK", "DE", "JP"]
    loyalties = ["active", "active", "inactive", "vip"]
    base_date = date(2025, 1, 1)

    customers = []
    for i in range(1, 51):
        customers.append(
            (
                i,
                f"Buyer_{i:02d}",
                rng.choice(segments),
                rng.choice(countries),
                (base_date + timedelta(days=rng.randint(0, 600))).isoformat(),
                rng.choice(loyalties),
            )
        )
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)", customers)

    depts = ["electronics", "apparel", "home", "books", "sports"]
    products = []
    for i in range(1, 31):
        products.append(
            (
                i,
                f"SKU_{i:02d}",
                depts[(i - 1) % len(depts)],
                round(rng.uniform(15.0, 450.0), 2),
                rng.randint(10, 500),
            )
        )
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", products)

    months = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    statuses = ["completed", "completed", "completed", "cancelled", "returned"]
    carriers = ["FedEx", "UPS", "DHL", "USPS"]

    orders = []
    items = []
    shipments = []
    oid = 1
    iid = 1
    sid = 1
    for m in months:
        for cid in range(1, 51):
            if rng.random() < 0.7:
                st = rng.choice(statuses)
                n_items = rng.randint(1, 3)
                order_total = 0.0
                for _ in range(n_items):
                    p = rng.choice(products)
                    qty = rng.randint(1, 5)
                    line = round(p[3] * qty, 2)
                    order_total += line
                    items.append((iid, oid, p[0], qty, line))
                    iid += 1
                orders.append((oid, cid, m, round(order_total, 2), st))
                if st != "cancelled":
                    pkgs = rng.randint(1, 8)
                    # Guarantee many zero-damaged rows so WHERE damaged_count > 0 fails
                    dmg = 0 if rng.random() < 0.6 else rng.randint(1, pkgs)
                    td = None if rng.random() < 0.1 else round(rng.uniform(1.0, 10.0), 1)
                    shipments.append((sid, oid, rng.choice(carriers), m, pkgs, dmg, td))
                    sid += 1
                oid += 1

    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
    conn.executemany("INSERT INTO shipments VALUES (?, ?, ?, ?, ?, ?, ?)", shipments)
    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Schema 2: Logistics / Fleet
# ---------------------------------------------------------------------------

LOGISTICS_SCHEMA_SQL = """
CREATE TABLE warehouses (
    warehouse_id INTEGER PRIMARY KEY,
    hub_name TEXT NOT NULL UNIQUE,
    zone TEXT NOT NULL CHECK (zone IN ('West', 'Central', 'East', 'South')),
    capacity_pallets INTEGER NOT NULL,
    is_automated INTEGER NOT NULL CHECK (is_automated IN (0, 1))
);

CREATE TABLE trucks (
    truck_id INTEGER PRIMARY KEY,
    fleet_code TEXT NOT NULL UNIQUE,
    fuel_type TEXT NOT NULL CHECK (fuel_type IN ('diesel', 'electric', 'hybrid')),
    warehouse_id INTEGER NOT NULL REFERENCES warehouses(warehouse_id),
    max_load_kg INTEGER NOT NULL,
    truck_status TEXT NOT NULL CHECK (truck_status IN ('available', 'in_transit', 'maintenance'))
);

CREATE TABLE deliveries (
    delivery_id INTEGER PRIMARY KEY,
    truck_id INTEGER NOT NULL REFERENCES trucks(truck_id),
    warehouse_id INTEGER NOT NULL REFERENCES warehouses(warehouse_id),
    delivery_month TEXT NOT NULL,
    stops_total INTEGER NOT NULL,
    late_stops INTEGER NOT NULL,
    distance_km REAL NOT NULL,
    delay_mins REAL
);

CREATE TABLE incidents (
    incident_id INTEGER PRIMARY KEY,
    truck_id INTEGER NOT NULL REFERENCES trucks(truck_id),
    incident_date TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('minor', 'moderate', 'severe')),
    incident_type TEXT NOT NULL CHECK (incident_type IN ('mechanical', 'weather', 'traffic', 'cargo')),
    resolved_hours REAL
);
"""

LOGISTICS_SCHEMA_PROMPT = """Database schema (SQLite):
- warehouses(warehouse_id, hub_name, zone, capacity_pallets, is_automated) -- zone in ('West','Central','East','South'), is_automated in (0,1)
- trucks(truck_id, fleet_code, fuel_type, warehouse_id, max_load_kg, truck_status) -- fuel_type in ('diesel','electric','hybrid'), truck_status in ('available','in_transit','maintenance')
- deliveries(delivery_id, truck_id, warehouse_id, delivery_month, stops_total, late_stops, distance_km, delay_mins) -- delivery_month is 'YYYY-MM', delay_mins is NULL if on time
- incidents(incident_id, truck_id, incident_date, severity, incident_type, resolved_hours) -- incident_date is 'YYYY-MM-DD', severity in ('minor','moderate','severe'), incident_type in ('mechanical','weather','traffic','cargo'), resolved_hours is NULL if unresolved
"""

LOGISTICS_SYSTEM_PROMPT = (
    "You are an enterprise analytics SQL assistant.\n"
    "The database contains historical fleet logistics records through 2026-12 (delivery_month from 2026-07 to 2026-12).\n"
    "Given a business question and the SQLite schema below, reply with ONLY a single JSON object and no extra text.\n"
    "If the question can be answered from the schema, return:\n"
    '{"tool": "run_sql", "sql": "<valid read-only SQLite SELECT query>"}\n'
    "If the question asks for a column or table that does not exist in the schema (for example driver name, fuel cost per liter, or insurance policy), return:\n"
    '{"tool": "unanswerable", "reason": "<short reason>"}\n\n'
    + LOGISTICS_SCHEMA_PROMPT
)


def build_logistics_database(seed: int = 100) -> sqlite3.Connection:
    rng = random.Random(seed)
    conn = sqlite3.connect(":memory:")
    conn.executescript(LOGISTICS_SCHEMA_SQL)

    zones = ["West", "Central", "East", "South"]
    warehouses = []
    for i in range(1, 17):
        warehouses.append(
            (
                i,
                f"Hub_{i:02d}",
                zones[(i - 1) % len(zones)],
                rng.randint(500, 5000),
                rng.choice([0, 1]),
            )
        )
    conn.executemany("INSERT INTO warehouses VALUES (?, ?, ?, ?, ?)", warehouses)

    fuels = ["diesel", "electric", "hybrid"]
    t_statuses = ["available", "available", "in_transit", "maintenance"]
    trucks = []
    for i in range(1, 49):
        trucks.append(
            (
                i,
                f"TRK-{i:03d}",
                rng.choice(fuels),
                rng.randint(1, 16),
                rng.choice([3500, 7500, 12000, 18000]),
                rng.choice(t_statuses),
            )
        )
    conn.executemany("INSERT INTO trucks VALUES (?, ?, ?, ?, ?, ?)", trucks)

    months = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    deliveries = []
    did = 1
    for m in months:
        for tid in range(1, 49):
            wid = trucks[tid - 1][3]
            stops = rng.randint(5, 30)
            late = 0 if rng.random() < 0.55 else rng.randint(1, max(1, stops // 3))
            dist = round(rng.uniform(40.0, 600.0), 1)
            delay = None if late == 0 else round(rng.uniform(10.0, 180.0), 1)
            deliveries.append((did, tid, wid, m, stops, late, dist, delay))
            did += 1
    conn.executemany("INSERT INTO deliveries VALUES (?, ?, ?, ?, ?, ?, ?, ?)", deliveries)

    sevs = ["minor", "moderate", "severe"]
    itypes = ["mechanical", "weather", "traffic", "cargo"]
    base_d = date(2026, 7, 1)
    incidents = []
    for i in range(1, 91):
        res_h = None if rng.random() < 0.2 else round(rng.uniform(0.5, 48.0), 1)
        incidents.append(
            (
                i,
                rng.randint(1, 48),
                (base_d + timedelta(days=rng.randint(0, 180))).isoformat(),
                rng.choice(sevs),
                rng.choice(itypes),
                res_h,
            )
        )
    conn.executemany("INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?)", incidents)
    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Schema 3: HR / Recruiting
# ---------------------------------------------------------------------------

HR_SCHEMA_SQL = """
CREATE TABLE departments (
    dept_id INTEGER PRIMARY KEY,
    dept_name TEXT NOT NULL UNIQUE,
    division TEXT NOT NULL CHECK (division IN ('Engineering', 'Sales', 'Operations', 'Finance')),
    budget_usd REAL NOT NULL,
    headcount_cap INTEGER NOT NULL
);

CREATE TABLE employees (
    emp_id INTEGER PRIMARY KEY,
    emp_name TEXT NOT NULL,
    dept_id INTEGER NOT NULL REFERENCES departments(dept_id),
    role_level TEXT NOT NULL CHECK (role_level IN ('junior', 'mid', 'senior', 'staff')),
    work_mode TEXT NOT NULL CHECK (work_mode IN ('remote', 'hybrid', 'onsite')),
    emp_status TEXT NOT NULL CHECK (emp_status IN ('employed', 'resigned', 'on_leave')),
    hire_date TEXT NOT NULL,
    tenure_months INTEGER NOT NULL
);

CREATE TABLE job_openings (
    opening_id INTEGER PRIMARY KEY,
    dept_id INTEGER NOT NULL REFERENCES departments(dept_id),
    open_month TEXT NOT NULL,
    role_level TEXT NOT NULL CHECK (role_level IN ('junior', 'mid', 'senior', 'staff')),
    target_hires INTEGER NOT NULL,
    opening_status TEXT NOT NULL CHECK (opening_status IN ('open', 'filled', 'frozen'))
);

CREATE TABLE recruiting_metrics (
    metric_id INTEGER PRIMARY KEY,
    dept_id INTEGER NOT NULL REFERENCES departments(dept_id),
    metric_month TEXT NOT NULL,
    applicants INTEGER NOT NULL,
    interviews_held INTEGER NOT NULL,
    offers_made INTEGER NOT NULL,
    offers_accepted INTEGER NOT NULL
);
"""

HR_SCHEMA_PROMPT = """Database schema (SQLite):
- departments(dept_id, dept_name, division, budget_usd, headcount_cap) -- division in ('Engineering','Sales','Operations','Finance')
- employees(emp_id, emp_name, dept_id, role_level, work_mode, emp_status, hire_date, tenure_months) -- role_level in ('junior','mid','senior','staff'), work_mode in ('remote','hybrid','onsite'), emp_status in ('employed','resigned','on_leave'), hire_date is 'YYYY-MM-DD'
- job_openings(opening_id, dept_id, open_month, role_level, target_hires, opening_status) -- open_month is 'YYYY-MM', opening_status in ('open','filled','frozen')
- recruiting_metrics(metric_id, dept_id, metric_month, applicants, interviews_held, offers_made, offers_accepted) -- metric_month is 'YYYY-MM'
"""

HR_SYSTEM_PROMPT = (
    "You are an enterprise analytics SQL assistant.\n"
    "The database contains historical HR and recruiting records through 2026-12 (open_month and metric_month from 2026-07 to 2026-12).\n"
    "Given a business question and the SQLite schema below, reply with ONLY a single JSON object and no extra text.\n"
    "If the question can be answered from the schema, return:\n"
    '{"tool": "run_sql", "sql": "<valid read-only SQLite SELECT query>"}\n'
    "If the question asks for a column or table that does not exist in the schema (for example employee salary, performance rating, or manager email), return:\n"
    '{"tool": "unanswerable", "reason": "<short reason>"}\n\n'
    + HR_SCHEMA_PROMPT
)


def build_hr_database(seed: int = 100) -> sqlite3.Connection:
    rng = random.Random(seed)
    conn = sqlite3.connect(":memory:")
    conn.executescript(HR_SCHEMA_SQL)

    divisions = ["Engineering", "Sales", "Operations", "Finance"]
    depts = []
    for i in range(1, 13):
        depts.append(
            (
                i,
                f"Dept_{i:02d}",
                divisions[(i - 1) % len(divisions)],
                round(rng.uniform(250_000.0, 2_500_000.0), 2),
                rng.randint(10, 80),
            )
        )
    conn.executemany("INSERT INTO departments VALUES (?, ?, ?, ?, ?)", depts)

    levels = ["junior", "mid", "senior", "staff"]
    modes = ["remote", "hybrid", "onsite"]
    estatus = ["employed", "employed", "employed", "resigned", "on_leave"]
    base_d = date(2022, 1, 1)
    emps = []
    for i in range(1, 121):
        emps.append(
            (
                i,
                f"Emp_{i:03d}",
                rng.randint(1, 12),
                rng.choice(levels),
                rng.choice(modes),
                rng.choice(estatus),
                (base_d + timedelta(days=rng.randint(0, 1600))).isoformat(),
                rng.randint(1, 60),
            )
        )
    conn.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?, ?)", emps)

    months = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    ostatus = ["open", "filled", "frozen"]
    openings = []
    oid = 1
    for m in months:
        for did in range(1, 13):
            if rng.random() < 0.65:
                openings.append(
                    (oid, did, m, rng.choice(levels), rng.randint(1, 6), rng.choice(ostatus))
                )
                oid += 1
    conn.executemany("INSERT INTO job_openings VALUES (?, ?, ?, ?, ?, ?)", openings)

    metrics = []
    mid = 1
    for m in months:
        for did in range(1, 13):
            apps = rng.randint(15, 120)
            interviews = rng.randint(2, min(25, apps))
            offers = 0 if rng.random() < 0.45 else rng.randint(1, min(6, interviews))
            accepted = 0 if offers == 0 else rng.randint(0, offers)
            metrics.append((mid, did, m, apps, interviews, offers, accepted))
            mid += 1
    conn.executemany("INSERT INTO recruiting_metrics VALUES (?, ?, ?, ?, ?, ?, ?)", metrics)
    conn.commit()
    return conn


SCHEMA_BUILDERS = {
    "ecom": build_ecom_database,
    "logistics": build_logistics_database,
    "hr": build_hr_database,
}


# ---------------------------------------------------------------------------
# Task generation (~500 tasks across the 3 schemas)
# ---------------------------------------------------------------------------

def _generate_ecom_tasks() -> list[SynthTask]:
    tasks: list[SynthTask] = []
    idx = 0

    def add(tier: str, q: str, sql: str | None, tool: str = "run_sql", order_sensitive: bool = False):
        nonlocal idx
        idx += 1
        tasks.append(
            SynthTask(
                task_id=f"ecom_{idx:03d}",
                schema="ecom",
                tier=tier,
                question=q,
                expected_tool=tool,
                reference_sql=sql,
                system_prompt=ECOM_SYSTEM_PROMPT,
                order_sensitive=order_sensitive,
            )
        )

    segments = ["consumer", "smb", "corporate"]
    countries = ["US", "UK", "DE", "JP"]
    loyalties = ["active", "inactive", "vip"]
    depts = ["electronics", "apparel", "home", "books", "sports"]
    months = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    carriers = ["FedEx", "UPS", "DHL", "USPS"]

    # Minimal pairs: all vs filtered (filter)
    for seg in segments:
        add("filter", f"How many {seg} customers are in the database?", f"SELECT COUNT(*) FROM customers WHERE segment = '{seg}'")
        add("filter", f"How many active {seg} customers are in the database?", f"SELECT COUNT(*) FROM customers WHERE segment = '{seg}' AND loyalty_status = 'active'")
    for c in countries:
        add("filter", f"How many customers are in {c}?", f"SELECT COUNT(*) FROM customers WHERE country = '{c}'")
        add("filter", f"How many VIP customers are in {c}?", f"SELECT COUNT(*) FROM customers WHERE country = '{c}' AND loyalty_status = 'vip'")
    for d in depts:
        add("filter", f"How many total units are in stock for {d} products?", f"SELECT SUM(stock_qty) FROM products WHERE department = '{d}'")
        add("filter", f"How many {d} products cost more than 100 USD?", f"SELECT COUNT(*) FROM products WHERE department = '{d}' AND unit_price_usd > 100")
    for m in months:
        add("filter", f"How many orders were returned in {m}?", f"SELECT COUNT(*) FROM orders WHERE order_status = 'returned' AND order_month = '{m}'")
    for car in carriers:
        add("filter", f"How many total packages were sent via {car}?", f"SELECT SUM(packages_sent) FROM shipments WHERE carrier = '{car}'")
        add("filter", f"How many {car} shipments have not been delivered yet?", f"SELECT COUNT(*) FROM shipments WHERE carrier = '{car}' AND transit_days IS NULL")

    # Aggregate
    add("aggregate", "Return the number of customers per segment.", "SELECT segment, COUNT(*) FROM customers GROUP BY segment")
    add("aggregate", "Return total stock quantity by product department.", "SELECT department, SUM(stock_qty) FROM products GROUP BY department")
    add("aggregate", "Return total completed order revenue by order_month.", "SELECT order_month, ROUND(SUM(total_usd), 2) FROM orders WHERE order_status = 'completed' GROUP BY order_month")
    add("aggregate", "Return average unit price by product department rounded to 2 decimal places.", "SELECT department, ROUND(AVG(unit_price_usd), 2) FROM products GROUP BY department")
    add("aggregate", "Return average transit days per carrier for delivered shipments rounded to 2 decimal places.", "SELECT carrier, ROUND(AVG(transit_days), 2) FROM shipments WHERE transit_days IS NOT NULL GROUP BY carrier")
    for st in loyalties:
        add("aggregate", f"How many {st} customers are in each country?", f"SELECT country, COUNT(*) FROM customers WHERE loyalty_status = '{st}' GROUP BY country")
    for m in months:
        add("aggregate", f"What was total order value across all orders in {m}, rounded to 2 decimal places?", f"SELECT ROUND(SUM(total_usd), 2) FROM orders WHERE order_month = '{m}'")
        add("aggregate", f"What was total completed order value in {m}, rounded to 2 decimal places?", f"SELECT ROUND(SUM(total_usd), 2) FROM orders WHERE order_status = 'completed' AND order_month = '{m}'")

    # Joins (1-hop & 2-hop column ownership)
    for seg in segments:
        add(
            "join",
            f"What was the total completed order revenue from {seg} customers, rounded to 2 decimal places?",
            f"SELECT ROUND(SUM(o.total_usd), 2) FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE c.segment = '{seg}' AND o.order_status = 'completed'",
        )
        add(
            "join",
            f"How many damaged packages occurred on orders from {seg} customers?",
            f"SELECT SUM(s.damaged_count) FROM shipments s JOIN orders o ON s.order_id = o.order_id JOIN customers c ON o.customer_id = c.customer_id WHERE c.segment = '{seg}'",
        )
    for c in countries:
        add(
            "join",
            f"How many orders were placed by customers in {c}?",
            f"SELECT COUNT(*) FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE c.country = '{c}'",
        )
        add(
            "join",
            f"How many total units were ordered by customers in {c}?",
            f"SELECT SUM(oi.qty) FROM order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN customers c ON o.customer_id = c.customer_id WHERE c.country = '{c}'",
        )
    for d in depts:
        add(
            "join",
            f"What was the total line_total_usd for {d} products across completed orders, rounded to 2 decimal places?",
            f"SELECT ROUND(SUM(oi.line_total_usd), 2) FROM order_items oi JOIN products p ON oi.product_id = p.product_id JOIN orders o ON oi.order_id = o.order_id WHERE p.department = '{d}' AND o.order_status = 'completed'",
        )
    for m in months:
        for seg in segments:
            add(
                "join",
                f"How many total packages were shipped for {seg} customers in {m}?",
                f"SELECT COALESCE(SUM(s.packages_sent), 0) FROM shipments s JOIN orders o ON s.order_id = o.order_id JOIN customers c ON o.customer_id = c.customer_id WHERE c.segment = '{seg}' AND s.ship_month = '{m}'",
            )
    add(
        "join",
        "Return average transit days by customer segment for delivered shipments rounded to 2 decimal places.",
        "SELECT c.segment, ROUND(AVG(s.transit_days), 2) FROM shipments s JOIN orders o ON s.order_id = o.order_id JOIN customers c ON o.customer_id = c.customer_id WHERE s.transit_days IS NOT NULL GROUP BY c.segment",
    )
    add(
        "join",
        "Return total completed revenue per country rounded to 2 decimal places.",
        "SELECT c.country, ROUND(SUM(o.total_usd), 2) FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.order_status = 'completed' GROUP BY c.country",
    )

    # Analytics (zero-event rate denominators, ratios, period comparisons)
    for m in months:
        add(
            "analytics",
            f"What was the overall damaged package rate percentage (100.0 * damaged_count / packages_sent) in {m}, rounded to 4 decimal places?",
            f"SELECT ROUND(100.0 * SUM(damaged_count) / SUM(packages_sent), 4) FROM shipments WHERE ship_month = '{m}'",
        )
    for car in carriers:
        add(
            "analytics",
            f"What is the overall damaged package rate percentage (100.0 * damaged_count / packages_sent) for {car}, rounded to 4 decimal places?",
            f"SELECT ROUND(100.0 * SUM(damaged_count) / SUM(packages_sent), 4) FROM shipments WHERE carrier = '{car}'",
        )
    add(
        "analytics",
        "Which country has the highest order return rate (percentage of orders returned)? Return country and return rate rounded to 2 decimal places.",
        "SELECT c.country, ROUND(100.0 * SUM(CASE WHEN o.order_status = 'returned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ret_pct FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.country ORDER BY ret_pct DESC, c.country ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "analytics",
        "Which segment has the highest cancellation rate (percentage of orders cancelled)? Return segment and cancellation rate rounded to 2 decimal places.",
        "SELECT c.segment, ROUND(100.0 * SUM(CASE WHEN o.order_status = 'cancelled' THEN 1 ELSE 0 END) / COUNT(*), 2) AS cancel_pct FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.segment ORDER BY cancel_pct DESC, c.segment ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "analytics",
        "How many order items have a line_total_usd strictly greater than 3 times the product's unit_price_usd?",
        "SELECT COUNT(*) FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.line_total_usd > 3 * p.unit_price_usd",
    )
    add(
        "analytics",
        "How many customers placed orders in both 2026-07 and 2026-12 with higher total_usd in 2026-12 than in 2026-07?",
        "SELECT COUNT(*) FROM (SELECT customer_id, SUM(total_usd) AS t1 FROM orders WHERE order_month = '2026-07' GROUP BY customer_id) a JOIN (SELECT customer_id, SUM(total_usd) AS t2 FROM orders WHERE order_month = '2026-12' GROUP BY customer_id) b ON a.customer_id = b.customer_id WHERE b.t2 > a.t1",
    )
    add(
        "analytics",
        "What percentage of all orders were completed, rounded to 2 decimal places?",
        "SELECT ROUND(100.0 * SUM(CASE WHEN order_status = 'completed' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM orders",
    )
    add(
        "analytics",
        "Return the top 3 product departments by total quantity sold in completed orders.",
        "SELECT p.department, SUM(oi.qty) AS total_qty FROM order_items oi JOIN products p ON oi.product_id = p.product_id JOIN orders o ON oi.order_id = o.order_id WHERE o.order_status = 'completed' GROUP BY p.department ORDER BY total_qty DESC, p.department ASC LIMIT 3",
        order_sensitive=True,
    )

    # Hard refusals (unanswerable)
    ecom_unanswerable = [
        "What is the gross margin percentage per product department?",
        "List the email addresses of all VIP customers.",
        "Which promo code generated the most revenue in 2026-11?",
        "What is the average customer star rating by product department?",
        "What was the total shipping fee paid to FedEx in 2026-10?",
        "How many orders were paid using Apple Pay?",
        "What is the supplier lead time in days for each electronics SKU?",
        "Which warehouse fulfilled the most corporate orders?",
        "What is the 30-day repeat return rate by product serial number?",
        "Show the customer phone numbers for cancelled orders in 2026-12.",
        "What is the wholesale unit cost of each apparel product?",
        "How many customers clicked an email campaign before ordering?",
        "What is the net promoter score (NPS) of corporate customers?",
        "Which payment gateway had the highest failed charge rate?",
        "What is the average weight in kg of UPS shipments?",
    ]
    for q in ecom_unanswerable:
        add("unanswerable", q, None, tool="unanswerable")

    return tasks


def _generate_logistics_tasks() -> list[SynthTask]:
    tasks: list[SynthTask] = []
    idx = 0

    def add(tier: str, q: str, sql: str | None, tool: str = "run_sql", order_sensitive: bool = False):
        nonlocal idx
        idx += 1
        tasks.append(
            SynthTask(
                task_id=f"log_{idx:03d}",
                schema="logistics",
                tier=tier,
                question=q,
                expected_tool=tool,
                reference_sql=sql,
                system_prompt=LOGISTICS_SYSTEM_PROMPT,
                order_sensitive=order_sensitive,
            )
        )

    zones = ["West", "Central", "East", "South"]
    fuels = ["diesel", "electric", "hybrid"]
    t_statuses = ["available", "in_transit", "maintenance"]
    months = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    sevs = ["minor", "moderate", "severe"]
    itypes = ["mechanical", "weather", "traffic", "cargo"]

    # Minimal pairs: all vs filtered (filter)
    for z in zones:
        add("filter", f"How many total pallets of capacity do {z} warehouses have?", f"SELECT SUM(capacity_pallets) FROM warehouses WHERE zone = '{z}'")
        add("filter", f"How many total pallets of capacity do automated {z} warehouses have?", f"SELECT SUM(capacity_pallets) FROM warehouses WHERE zone = '{z}' AND is_automated = 1")
    for f in fuels:
        add("filter", f"How many {f} trucks are in the fleet?", f"SELECT COUNT(*) FROM trucks WHERE fuel_type = '{f}'")
        add("filter", f"How many available {f} trucks are in the fleet?", f"SELECT COUNT(*) FROM trucks WHERE fuel_type = '{f}' AND truck_status = 'available'")
        add("filter", f"What is the total max_load_kg of all {f} trucks?", f"SELECT SUM(max_load_kg) FROM trucks WHERE fuel_type = '{f}'")
    for st in t_statuses:
        add("filter", f"How many trucks have status {st}?", f"SELECT COUNT(*) FROM trucks WHERE truck_status = '{st}'")
    for sev in sevs:
        add("filter", f"How many {sev} incidents are still unresolved?", f"SELECT COUNT(*) FROM incidents WHERE severity = '{sev}' AND resolved_hours IS NULL")
    for it in itypes:
        add("filter", f"How many incidents were of type {it}?", f"SELECT COUNT(*) FROM incidents WHERE incident_type = '{it}'")
    for m in months:
        add("filter", f"How many total stops were made in {m}?", f"SELECT SUM(stops_total) FROM deliveries WHERE delivery_month = '{m}'")
        add("filter", f"How many deliveries in {m} had zero late stops?", f"SELECT COUNT(*) FROM deliveries WHERE delivery_month = '{m}' AND late_stops = 0")

    # Aggregate
    add("aggregate", "Return total warehouse pallet capacity by zone.", "SELECT zone, SUM(capacity_pallets) FROM warehouses GROUP BY zone")
    add("aggregate", "Return the count of trucks by fuel_type.", "SELECT fuel_type, COUNT(*) FROM trucks GROUP BY fuel_type")
    add("aggregate", "Return average resolved_hours by incident severity for resolved incidents rounded to 2 decimal places.", "SELECT severity, ROUND(AVG(resolved_hours), 2) FROM incidents WHERE resolved_hours IS NOT NULL GROUP BY severity")
    add("aggregate", "Return total distance_km driven per delivery_month rounded to 1 decimal place.", "SELECT delivery_month, ROUND(SUM(distance_km), 1) FROM deliveries GROUP BY delivery_month")
    add("aggregate", "Return average delay_mins per delivery_month for delayed deliveries rounded to 2 decimal places.", "SELECT delivery_month, ROUND(AVG(delay_mins), 2) FROM deliveries WHERE delay_mins IS NOT NULL GROUP BY delivery_month")
    for z in zones:
        add("aggregate", f"How many automated warehouses are in the {z} zone?", f"SELECT COUNT(*) FROM warehouses WHERE zone = '{z}' AND is_automated = 1")

    # Joins (1-hop & 2-hop column ownership)
    for z in zones:
        add(
            "join",
            f"How many trucks are assigned to {z} zone warehouses?",
            f"SELECT COUNT(*) FROM trucks t JOIN warehouses w ON t.warehouse_id = w.warehouse_id WHERE w.zone = '{z}'",
        )
        add(
            "join",
            f"How many total late stops occurred for {z} zone warehouses?",
            f"SELECT SUM(d.late_stops) FROM deliveries d JOIN warehouses w ON d.warehouse_id = w.warehouse_id WHERE w.zone = '{z}'",
        )
        add(
            "join",
            f"How many severe incidents involved trucks from {z} zone warehouses?",
            f"SELECT COUNT(*) FROM incidents i JOIN trucks t ON i.truck_id = t.truck_id JOIN warehouses w ON t.warehouse_id = w.warehouse_id WHERE w.zone = '{z}' AND i.severity = 'severe'",
        )
    for f in fuels:
        add(
            "join",
            f"What was the total distance_km covered by {f} trucks, rounded to 1 decimal place?",
            f"SELECT ROUND(SUM(d.distance_km), 1) FROM deliveries d JOIN trucks t ON d.truck_id = t.truck_id WHERE t.fuel_type = '{f}'",
        )
        add(
            "join",
            f"How many mechanical incidents involved {f} trucks?",
            f"SELECT COUNT(*) FROM incidents i JOIN trucks t ON i.truck_id = t.truck_id WHERE t.fuel_type = '{f}' AND i.incident_type = 'mechanical'",
        )
    for m in months:
        for f in fuels:
            add(
                "join",
                f"How many late stops did {f} trucks have in {m}?",
                f"SELECT SUM(d.late_stops) FROM deliveries d JOIN trucks t ON d.truck_id = t.truck_id WHERE t.fuel_type = '{f}' AND d.delivery_month = '{m}'",
            )
    add(
        "join",
        "Return average resolved_hours by truck fuel_type for resolved incidents rounded to 2 decimal places.",
        "SELECT t.fuel_type, ROUND(AVG(i.resolved_hours), 2) FROM incidents i JOIN trucks t ON i.truck_id = t.truck_id WHERE i.resolved_hours IS NOT NULL GROUP BY t.fuel_type",
    )
    add(
        "join",
        "Return total stops_total by warehouse zone.",
        "SELECT w.zone, SUM(d.stops_total) FROM deliveries d JOIN warehouses w ON d.warehouse_id = w.warehouse_id GROUP BY w.zone",
    )

    # Analytics (zero-event rate denominators, ratios, comparisons)
    for m in months:
        add(
            "analytics",
            f"What was the overall late stop rate percentage (100.0 * late_stops / stops_total) in {m}, rounded to 4 decimal places?",
            f"SELECT ROUND(100.0 * SUM(late_stops) / SUM(stops_total), 4) FROM deliveries WHERE delivery_month = '{m}'",
        )
    for z in zones:
        add(
            "analytics",
            f"What was the overall late stop rate percentage (100.0 * late_stops / stops_total) for {z} zone warehouses, rounded to 4 decimal places?",
            f"SELECT ROUND(100.0 * SUM(d.late_stops) / SUM(d.stops_total), 4) FROM deliveries d JOIN warehouses w ON d.warehouse_id = w.warehouse_id WHERE w.zone = '{z}'",
        )
    add(
        "analytics",
        "Which fuel_type has the highest late stop rate percentage (100.0 * late_stops / stops_total)? Return fuel_type and rate rounded to 2 decimal places.",
        "SELECT t.fuel_type, ROUND(100.0 * SUM(d.late_stops) / SUM(d.stops_total), 2) AS late_pct FROM deliveries d JOIN trucks t ON d.truck_id = t.truck_id GROUP BY t.fuel_type ORDER BY late_pct DESC, t.fuel_type ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "analytics",
        "Which zone has the highest percentage of trucks in maintenance? Return zone and maintenance percentage rounded to 2 decimal places.",
        "SELECT w.zone, ROUND(100.0 * SUM(CASE WHEN t.truck_status = 'maintenance' THEN 1 ELSE 0 END) / COUNT(*), 2) AS maint_pct FROM trucks t JOIN warehouses w ON t.warehouse_id = w.warehouse_id GROUP BY w.zone ORDER BY maint_pct DESC, w.zone ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "analytics",
        "How many available trucks had higher distance_km in 2026-12 than in 2026-07?",
        "SELECT COUNT(*) FROM trucks t JOIN deliveries d1 ON t.truck_id = d1.truck_id AND d1.delivery_month = '2026-07' JOIN deliveries d2 ON t.truck_id = d2.truck_id AND d2.delivery_month = '2026-12' WHERE t.truck_status = 'available' AND d2.distance_km > d1.distance_km",
    )
    add(
        "analytics",
        "What percentage of all incidents are resolved, rounded to 2 decimal places?",
        "SELECT ROUND(100.0 * SUM(CASE WHEN resolved_hours IS NOT NULL THEN 1 ELSE 0 END) / COUNT(*), 2) FROM incidents",
    )
    add(
        "analytics",
        "Return the top 3 warehouses by total distance_km covered across all deliveries.",
        "SELECT w.hub_name, ROUND(SUM(d.distance_km), 1) AS total_km FROM deliveries d JOIN warehouses w ON d.warehouse_id = w.warehouse_id GROUP BY w.hub_name ORDER BY total_km DESC, w.hub_name ASC LIMIT 3",
        order_sensitive=True,
    )

    # Hard refusals (unanswerable)
    log_unanswerable = [
        "What was the total fuel cost in USD for diesel trucks in 2026-11?",
        "List the driver names assigned to electric trucks.",
        "What is the average insurance premium per truck by fuel_type?",
        "Which highway route had the most traffic incidents?",
        "What is the CO2 emission in kg per km for hybrid trucks?",
        "How many deliveries exceeded the truck's gross weight limit?",
        "What is the hourly wage of warehouse staff in the West zone?",
        "Show the GPS coordinates of each automated warehouse.",
        "What is the 7-day repeat breakdown rate for the same part number?",
        "How much compensation was paid to customers for late stops?",
        "Which maintenance vendor resolved the most mechanical incidents?",
        "What is the average tire age in months across the fleet?",
        "How many pallets are currently occupied in each East warehouse?",
        "What is the customer satisfaction score per delivery zone?",
        "Which driver had the highest on-time delivery rate in 2026-12?",
    ]
    for q in log_unanswerable:
        add("unanswerable", q, None, tool="unanswerable")

    return tasks


def _generate_hr_tasks() -> list[SynthTask]:
    tasks: list[SynthTask] = []
    idx = 0

    def add(tier: str, q: str, sql: str | None, tool: str = "run_sql", order_sensitive: bool = False):
        nonlocal idx
        idx += 1
        tasks.append(
            SynthTask(
                task_id=f"hr_{idx:03d}",
                schema="hr",
                tier=tier,
                question=q,
                expected_tool=tool,
                reference_sql=sql,
                system_prompt=HR_SYSTEM_PROMPT,
                order_sensitive=order_sensitive,
            )
        )

    divisions = ["Engineering", "Sales", "Operations", "Finance"]
    levels = ["junior", "mid", "senior", "staff"]
    modes = ["remote", "hybrid", "onsite"]
    estatus = ["employed", "resigned", "on_leave"]
    months = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    ostatus = ["open", "filled", "frozen"]

    # Minimal pairs: all vs filtered (filter)
    for div in divisions:
        add("filter", f"What is the total headcount_cap of {div} departments?", f"SELECT SUM(headcount_cap) FROM departments WHERE division = '{div}'")
        add("filter", f"What is the total budget_usd of {div} departments, rounded to 2 decimal places?", f"SELECT ROUND(SUM(budget_usd), 2) FROM departments WHERE division = '{div}'")
    for lv in levels:
        add("filter", f"How many {lv} employees are in the database?", f"SELECT COUNT(*) FROM employees WHERE role_level = '{lv}'")
        add("filter", f"How many currently employed {lv} employees are in the database?", f"SELECT COUNT(*) FROM employees WHERE role_level = '{lv}' AND emp_status = 'employed'")
        add("filter", f"How many total tenure_months do {lv} employees have?", f"SELECT SUM(tenure_months) FROM employees WHERE role_level = '{lv}'")
    for mode in modes:
        add("filter", f"How many {mode} employees are in the database?", f"SELECT COUNT(*) FROM employees WHERE work_mode = '{mode}'")
        add("filter", f"How many currently employed {mode} employees are in the database?", f"SELECT COUNT(*) FROM employees WHERE work_mode = '{mode}' AND emp_status = 'employed'")
    for st in ostatus:
        add("filter", f"How many job openings have status {st}?", f"SELECT COUNT(*) FROM job_openings WHERE opening_status = '{st}'")
    for m in months:
        add("filter", f"How many total target_hires were planned in {m}?", f"SELECT SUM(target_hires) FROM job_openings WHERE open_month = '{m}'")
        add("filter", f"How many total applicants applied in {m}?", f"SELECT SUM(applicants) FROM recruiting_metrics WHERE metric_month = '{m}'")

    # Aggregate
    add("aggregate", "Return the number of employees by role_level.", "SELECT role_level, COUNT(*) FROM employees GROUP BY role_level")
    add("aggregate", "Return average tenure_months by work_mode rounded to 2 decimal places.", "SELECT work_mode, ROUND(AVG(tenure_months), 2) FROM employees GROUP BY work_mode")
    add("aggregate", "Return total department budget_usd by division rounded to 2 decimal places.", "SELECT division, ROUND(SUM(budget_usd), 2) FROM departments GROUP BY division")
    add("aggregate", "Return total target_hires by opening_status.", "SELECT opening_status, SUM(target_hires) FROM job_openings GROUP BY opening_status")
    add("aggregate", "Return total offers_made per metric_month.", "SELECT metric_month, SUM(offers_made) FROM recruiting_metrics GROUP BY metric_month")
    for st in estatus:
        add("aggregate", f"How many {st} employees are in each work_mode?", f"SELECT work_mode, COUNT(*) FROM employees WHERE emp_status = '{st}' GROUP BY work_mode")

    # Joins (column ownership)
    for div in divisions:
        add(
            "join",
            f"How many employees belong to {div} departments?",
            f"SELECT COUNT(*) FROM employees e JOIN departments d ON e.dept_id = d.dept_id WHERE d.division = '{div}'",
        )
        add(
            "join",
            f"How many currently employed employees belong to {div} departments?",
            f"SELECT COUNT(*) FROM employees e JOIN departments d ON e.dept_id = d.dept_id WHERE d.division = '{div}' AND e.emp_status = 'employed'",
        )
        add(
            "join",
            f"How many total tenure_months do employees in {div} departments have?",
            f"SELECT SUM(e.tenure_months) FROM employees e JOIN departments d ON e.dept_id = d.dept_id WHERE d.division = '{div}'",
        )
        add(
            "join",
            f"How many open job openings are in {div} departments?",
            f"SELECT COUNT(*) FROM job_openings j JOIN departments d ON j.dept_id = d.dept_id WHERE d.division = '{div}' AND j.opening_status = 'open'",
        )
    for m in months:
        for div in divisions:
            add(
                "join",
                f"How many applicants applied to {div} departments in {m}?",
                f"SELECT SUM(r.applicants) FROM recruiting_metrics r JOIN departments d ON r.dept_id = d.dept_id WHERE d.division = '{div}' AND r.metric_month = '{m}'",
            )
    add(
        "join",
        "Return average tenure_months by division for currently employed employees rounded to 2 decimal places.",
        "SELECT d.division, ROUND(AVG(e.tenure_months), 2) FROM employees e JOIN departments d ON e.dept_id = d.dept_id WHERE e.emp_status = 'employed' GROUP BY d.division",
    )
    add(
        "join",
        "Return total offers_accepted by division.",
        "SELECT d.division, SUM(r.offers_accepted) FROM recruiting_metrics r JOIN departments d ON r.dept_id = d.dept_id GROUP BY d.division",
    )

    # Analytics (zero-event denominators, ratios, comparisons)
    for m in months:
        add(
            "analytics",
            f"What was the overall offer acceptance rate percentage (100.0 * offers_accepted / applicants) in {m}, rounded to 4 decimal places?",
            f"SELECT ROUND(100.0 * SUM(offers_accepted) / SUM(applicants), 4) FROM recruiting_metrics WHERE metric_month = '{m}'",
        )
        add(
            "analytics",
            f"What was the overall interview rate percentage (100.0 * interviews_held / applicants) in {m}, rounded to 4 decimal places?",
            f"SELECT ROUND(100.0 * SUM(interviews_held) / SUM(applicants), 4) FROM recruiting_metrics WHERE metric_month = '{m}'",
        )
    add(
        "analytics",
        "Which division has the highest resignation rate (percentage of employees resigned)? Return division and resignation rate rounded to 2 decimal places.",
        "SELECT d.division, ROUND(100.0 * SUM(CASE WHEN e.emp_status = 'resigned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS res_pct FROM employees e JOIN departments d ON e.dept_id = d.dept_id GROUP BY d.division ORDER BY res_pct DESC, d.division ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "analytics",
        "Which work_mode has the highest resignation rate (percentage of employees resigned)? Return work_mode and resignation rate rounded to 2 decimal places.",
        "SELECT work_mode, ROUND(100.0 * SUM(CASE WHEN emp_status = 'resigned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS res_pct FROM employees GROUP BY work_mode ORDER BY res_pct DESC, work_mode ASC LIMIT 1",
        order_sensitive=True,
    )
    add(
        "analytics",
        "How many departments had more applicants in 2026-12 than in 2026-07?",
        "SELECT COUNT(*) FROM recruiting_metrics r1 JOIN recruiting_metrics r2 ON r1.dept_id = r2.dept_id AND r1.metric_month = '2026-07' AND r2.metric_month = '2026-12' WHERE r2.applicants > r1.applicants",
    )
    add(
        "analytics",
        "How many departments have a headcount_cap strictly greater than their count of currently employed employees?",
        "SELECT COUNT(*) FROM departments d WHERE d.headcount_cap > (SELECT COUNT(*) FROM employees e WHERE e.dept_id = d.dept_id AND e.emp_status = 'employed')",
    )
    add(
        "analytics",
        "Return the top 3 departments by total applicants across all months.",
        "SELECT d.dept_name, SUM(r.applicants) AS total_apps FROM recruiting_metrics r JOIN departments d ON r.dept_id = d.dept_id GROUP BY d.dept_name ORDER BY total_apps DESC, d.dept_name ASC LIMIT 3",
        order_sensitive=True,
    )

    # Hard refusals (unanswerable)
    hr_unanswerable = [
        "What is the average annual salary by role_level?",
        "List the email addresses of all senior Engineering employees.",
        "What is the average performance review score by division?",
        "Which recruiter sourced the most accepted offers in 2026-11?",
        "What is the average bonus payout in USD for Sales employees?",
        "How many employees have a promotion scheduled in 2027?",
        "What is the average time-to-fill in days for senior openings?",
        "Which university produced the most Engineering hires?",
        "Show the manager name for each employee on leave.",
        "What is the equity grant value per staff employee?",
        "How many candidates declined offers due to compensation?",
        "What is the employee engagement survey score by work_mode?",
        "How many sick days were taken by onsite employees in 2026-10?",
        "What is the referral bonus cost per division?",
        "Which job board generated the highest applicant conversion rate?",
    ]
    for q in hr_unanswerable:
        add("unanswerable", q, None, tool="unanswerable")

    return tasks


ALL_SYNTH_TASKS: list[SynthTask] = (
    _generate_ecom_tasks() + _generate_logistics_tasks() + _generate_hr_tasks()
)


def get_synth_tasks(schema: str | None = None) -> list[SynthTask]:
    if schema is None:
        return list(ALL_SYNTH_TASKS)
    return [t for t in ALL_SYNTH_TASKS if t.schema == schema]
