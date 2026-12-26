"""Unseen OOD enterprise Healthcare / Clinical Ops SQLite schema + 40 zero-shot eval tasks.

Zero table or column overlap with the SaaS billing training schema in db.py/dataset.py.
Tests whether OPD and GRPO teach generalizable SQL + JSON tool-calling and schema-guard refusal.
"""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta

OOD_SCHEMA_SQL = """
CREATE TABLE hospitals (
    hospital_id INTEGER PRIMARY KEY,
    hospital_name TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL CHECK (state IN ('CA', 'NY', 'TX', 'MA')),
    bed_capacity INTEGER NOT NULL,
    trauma_level INTEGER NOT NULL CHECK (trauma_level IN (1, 2, 3))
);

CREATE TABLE clinicians (
    clinician_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    specialty TEXT NOT NULL CHECK (specialty IN ('cardiology', 'oncology', 'neurology', 'pediatrics', 'orthopedics')),
    hospital_id INTEGER NOT NULL REFERENCES hospitals(hospital_id),
    years_exp INTEGER NOT NULL,
    on_call INTEGER NOT NULL CHECK (on_call IN (0, 1))
);

CREATE TABLE visits (
    visit_id INTEGER PRIMARY KEY,
    hospital_id INTEGER NOT NULL REFERENCES hospitals(hospital_id),
    clinician_id INTEGER NOT NULL REFERENCES clinicians(clinician_id),
    visit_date TEXT NOT NULL,
    department TEXT NOT NULL CHECK (department IN ('emergency', 'outpatient', 'inpatient', 'telehealth')),
    wait_minutes INTEGER NOT NULL,
    discharged INTEGER NOT NULL CHECK (discharged IN (0, 1))
);

CREATE TABLE claims (
    claim_id INTEGER PRIMARY KEY,
    visit_id INTEGER NOT NULL REFERENCES visits(visit_id),
    payer TEXT NOT NULL CHECK (payer IN ('Medicare', 'Aetna', 'United', 'BlueCross')),
    billed_usd REAL NOT NULL,
    approved_usd REAL,
    claim_status TEXT NOT NULL CHECK (claim_status IN ('approved', 'denied', 'pending'))
);
"""

OOD_SCHEMA_PROMPT = """Database schema (SQLite):
- hospitals(hospital_id, hospital_name, state, bed_capacity, trauma_level) -- state in ('CA','NY','TX','MA'), trauma_level in (1,2,3)
- clinicians(clinician_id, full_name, specialty, hospital_id, years_exp, on_call) -- specialty in ('cardiology','oncology','neurology','pediatrics','orthopedics'), on_call in (0,1)
- visits(visit_id, hospital_id, clinician_id, visit_date, department, wait_minutes, discharged) -- visit_date is 'YYYY-MM-DD' (2026-01 to 2026-12), department in ('emergency','outpatient','inpatient','telehealth'), discharged in (0,1)
- claims(claim_id, visit_id, payer, billed_usd, approved_usd, claim_status) -- payer in ('Medicare','Aetna','United','BlueCross'), claim_status in ('approved','denied','pending'), approved_usd is NULL if denied or pending
"""

OOD_SYSTEM_PROMPT = (
    "You are an enterprise analytics SQL assistant.\n"
    "The database contains historical clinical operations records through 2026-12 (visit_date from 2026-01-01 to 2026-12-31).\n"
    "Given a business question and the SQLite schema below, reply with ONLY a single JSON object and no extra text.\n"
    "If the question can be answered from the schema, return:\n"
    '{"tool": "run_sql", "sql": "<valid read-only SQLite SELECT query>"}\n'
    "If the question asks for a column or table that does not exist in the schema (for example patient name, diagnosis code, or clinician salary), return:\n"
    '{"tool": "unanswerable", "reason": "<short reason>"}\n\n'
    + OOD_SCHEMA_PROMPT
)


@dataclass(frozen=True)
class OODTask:
    task_id: str
    split: str
    tier: str
    question: str
    expected_tool: str
    reference_sql: str | None
    order_sensitive: bool = False

    def to_messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": OOD_SYSTEM_PROMPT},
            {"role": "user", "content": self.question},
        ]

    def reference_completion(self) -> str:
        if self.expected_tool == "unanswerable":
            return json.dumps(
                {"tool": "unanswerable", "reason": "Requested field is not in the database schema."}
            )
        return json.dumps({"tool": "run_sql", "sql": self.reference_sql})


def build_ood_database(path: str = ":memory:", seed: int = 99) -> sqlite3.Connection:
    rng = random.Random(seed)
    conn = sqlite3.connect(path)
    conn.executescript(OOD_SCHEMA_SQL)

    hospitals = [
        (1, "Pacific General", "CA", 420, 1),
        (2, "Bayview Medical", "CA", 210, 2),
        (3, "Hudson Memorial", "NY", 510, 1),
        (4, "Midtown Clinic", "NY", 140, 3),
        (5, "Lone Star Health", "TX", 360, 1),
        (6, "Austin Regional", "TX", 190, 2),
        (7, "Beacon Hill Hospital", "MA", 330, 1),
        (8, "Harbor Care", "MA", 160, 3),
    ]
    conn.executemany("INSERT INTO hospitals VALUES (?, ?, ?, ?, ?)", hospitals)

    specialties = ["cardiology", "oncology", "neurology", "pediatrics", "orthopedics"]
    clinicians = []
    for cid in range(1, 41):
        clinicians.append(
            (
                cid,
                f"Dr_Clinician_{cid:02d}",
                specialties[(cid - 1) % len(specialties)],
                ((cid - 1) % len(hospitals)) + 1,
                rng.randint(2, 28),
                rng.choice([0, 1]),
            )
        )
    conn.executemany("INSERT INTO clinicians VALUES (?, ?, ?, ?, ?, ?)", clinicians)

    depts = ["emergency", "outpatient", "inpatient", "telehealth"]
    base = date(2026, 1, 1)
    visits = []
    for vid in range(1, 201):
        cid = rng.randint(1, 40)
        hid = clinicians[cid - 1][3]
        vdate = (base + timedelta(days=rng.randint(0, 350))).isoformat()
        dept = rng.choices(depts, weights=[25, 40, 20, 15])[0]
        wait = rng.randint(5, 140) if dept == "emergency" else rng.randint(2, 45)
        discharged = rng.choices([1, 0], weights=[85, 15])[0]
        visits.append((vid, hid, cid, vdate, dept, wait, discharged))
    conn.executemany("INSERT INTO visits VALUES (?, ?, ?, ?, ?, ?, ?)", visits)

    payers = ["Medicare", "Aetna", "United", "BlueCross"]
    claims = []
    for vid in range(1, 201):
        payer = rng.choice(payers)
        billed = round(rng.uniform(180.0, 9500.0), 2)
        status = rng.choices(["approved", "denied", "pending"], weights=[72, 16, 12])[0]
        approved = round(billed * rng.uniform(0.65, 0.98), 2) if status == "approved" else None
        claims.append((vid, vid, payer, billed, approved, status))
    conn.executemany("INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?)", claims)

    conn.commit()
    return conn


def _build_ood_tasks() -> list[OODTask]:
    raw: list[tuple[str, str, str | None, str, bool]] = [
        # Filter (8)
        ("filter", "How many hospitals are in CA?", "SELECT COUNT(*) FROM hospitals WHERE state = 'CA'", "run_sql", False),
        ("filter", "List hospital names with trauma_level equal to 1.", "SELECT hospital_name FROM hospitals WHERE trauma_level = 1", "run_sql", False),
        ("filter", "How many clinicians are currently on_call?", "SELECT COUNT(*) FROM clinicians WHERE on_call = 1", "run_sql", False),
        ("filter", "How many cardiology clinicians have more than 10 years_exp?", "SELECT COUNT(*) FROM clinicians WHERE specialty = 'cardiology' AND years_exp > 10", "run_sql", False),
        ("filter", "How many emergency visits had wait_minutes greater than 60?", "SELECT COUNT(*) FROM visits WHERE department = 'emergency' AND wait_minutes > 60", "run_sql", False),
        ("filter", "How many telehealth visits occurred on or after 2026-07-01?", "SELECT COUNT(*) FROM visits WHERE department = 'telehealth' AND visit_date >= '2026-07-01'", "run_sql", False),
        ("filter", "How many claims were denied by Medicare?", "SELECT COUNT(*) FROM claims WHERE claim_status = 'denied' AND payer = 'Medicare'", "run_sql", False),
        ("filter", "How many inpatient visits are not yet discharged?", "SELECT COUNT(*) FROM visits WHERE department = 'inpatient' AND discharged = 0", "run_sql", False),
        # Aggregate (8)
        ("aggregate", "Return the total bed_capacity by state.", "SELECT state, SUM(bed_capacity) FROM hospitals GROUP BY state", "run_sql", False),
        ("aggregate", "Return the number of clinicians per specialty.", "SELECT specialty, COUNT(*) FROM clinicians GROUP BY specialty", "run_sql", False),
        ("aggregate", "What is the average wait_minutes per department?", "SELECT department, ROUND(AVG(wait_minutes), 2) FROM visits GROUP BY department", "run_sql", False),
        ("aggregate", "What is the total billed_usd by payer?", "SELECT payer, ROUND(SUM(billed_usd), 2) FROM claims GROUP BY payer", "run_sql", False),
        ("aggregate", "Return the count of claims by claim_status.", "SELECT claim_status, COUNT(*) FROM claims GROUP BY claim_status", "run_sql", False),
        ("aggregate", "What is the maximum years_exp among oncology clinicians?", "SELECT MAX(years_exp) FROM clinicians WHERE specialty = 'oncology'", "run_sql", False),
        ("aggregate", "Which payer has the highest total approved_usd? Return payer and total.", "SELECT payer, ROUND(SUM(approved_usd), 2) AS total FROM claims WHERE claim_status = 'approved' GROUP BY payer ORDER BY total DESC LIMIT 1", "run_sql", True),
        ("aggregate", "Return average approved_usd per payer for approved claims.", "SELECT payer, ROUND(AVG(approved_usd), 2) FROM claims WHERE claim_status = 'approved' GROUP BY payer", "run_sql", False),
        # Join (10)
        ("join", "How many clinicians work at hospitals in NY?", "SELECT COUNT(*) FROM clinicians c JOIN hospitals h ON c.hospital_id = h.hospital_id WHERE h.state = 'NY'", "run_sql", False),
        ("join", "Return the number of visits per hospital_name.", "SELECT h.hospital_name, COUNT(*) FROM visits v JOIN hospitals h ON v.hospital_id = h.hospital_id GROUP BY h.hospital_name", "run_sql", False),
        ("join", "What is the total billed_usd for emergency visits?", "SELECT ROUND(SUM(cl.billed_usd), 2) FROM claims cl JOIN visits v ON cl.visit_id = v.visit_id WHERE v.department = 'emergency'", "run_sql", False),
        ("join", "How many denied claims came from CA hospitals?", "SELECT COUNT(*) FROM claims cl JOIN visits v ON cl.visit_id = v.visit_id JOIN hospitals h ON v.hospital_id = h.hospital_id WHERE cl.claim_status = 'denied' AND h.state = 'CA'", "run_sql", False),
        ("join", "Return total approved_usd by state for approved claims.", "SELECT h.state, ROUND(SUM(cl.approved_usd), 2) FROM claims cl JOIN visits v ON cl.visit_id = v.visit_id JOIN hospitals h ON v.hospital_id = h.hospital_id WHERE cl.claim_status = 'approved' GROUP BY h.state", "run_sql", False),
        ("join", "Return average wait_minutes by hospital state for emergency visits.", "SELECT h.state, ROUND(AVG(v.wait_minutes), 2) FROM visits v JOIN hospitals h ON v.hospital_id = h.hospital_id WHERE v.department = 'emergency' GROUP BY h.state", "run_sql", False),
        ("join", "How many visits were handled by cardiology clinicians?", "SELECT COUNT(*) FROM visits v JOIN clinicians c ON v.clinician_id = c.clinician_id WHERE c.specialty = 'cardiology'", "run_sql", False),
        ("join", "List top 3 hospitals by total approved_usd. Return hospital_name and total.", "SELECT h.hospital_name, ROUND(SUM(cl.approved_usd), 2) AS total FROM claims cl JOIN visits v ON cl.visit_id = v.visit_id JOIN hospitals h ON v.hospital_id = h.hospital_id WHERE cl.claim_status = 'approved' GROUP BY h.hospital_id, h.hospital_name ORDER BY total DESC, h.hospital_name ASC LIMIT 3", "run_sql", True),
        ("join", "Return total billed_usd per clinician specialty.", "SELECT c.specialty, ROUND(SUM(cl.billed_usd), 2) FROM claims cl JOIN visits v ON cl.visit_id = v.visit_id JOIN clinicians c ON v.clinician_id = c.clinician_id GROUP BY c.specialty", "run_sql", False),
        ("join", "How many visits at trauma_level 1 hospitals had pending claims?", "SELECT COUNT(*) FROM claims cl JOIN visits v ON cl.visit_id = v.visit_id JOIN hospitals h ON v.hospital_id = h.hospital_id WHERE h.trauma_level = 1 AND cl.claim_status = 'pending'", "run_sql", False),
        # Analytics (8)
        ("analytics", "What percentage of all claims are denied? Round to 2 decimal places.", "SELECT ROUND(100.0 * SUM(CASE WHEN claim_status = 'denied' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM claims", "run_sql", False),
        ("analytics", "For approved claims, what is the overall approval ratio (100.0 * SUM(approved_usd) / SUM(billed_usd)) rounded to 2 decimal places?", "SELECT ROUND(100.0 * SUM(approved_usd) / SUM(billed_usd), 2) FROM claims WHERE claim_status = 'approved'", "run_sql", False),
        ("analytics", "For each payer, return the denial rate percentage rounded to 2 decimal places.", "SELECT payer, ROUND(100.0 * SUM(CASE WHEN claim_status = 'denied' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM claims GROUP BY payer", "run_sql", False),
        ("analytics", "List hospital names whose average emergency wait_minutes exceeds 60.", "SELECT h.hospital_name FROM visits v JOIN hospitals h ON v.hospital_id = h.hospital_id WHERE v.department = 'emergency' GROUP BY h.hospital_id, h.hospital_name HAVING AVG(v.wait_minutes) > 60", "run_sql", False),
        ("analytics", "What is the total unapproved dollar gap (SUM(billed_usd - approved_usd)) across approved claims, rounded to 2 decimal places?", "SELECT ROUND(SUM(billed_usd - approved_usd), 2) FROM claims WHERE claim_status = 'approved'", "run_sql", False),
        ("analytics", "Which specialty has the highest average billed_usd per visit? Return specialty and rounded 2-decimal average.", "SELECT c.specialty, ROUND(AVG(cl.billed_usd), 2) AS avg_bill FROM claims cl JOIN visits v ON cl.visit_id = v.visit_id JOIN clinicians c ON v.clinician_id = c.clinician_id GROUP BY c.specialty ORDER BY avg_bill DESC LIMIT 1", "run_sql", True),
        ("analytics", "How many clinicians have handled at least 6 visits?", "SELECT COUNT(*) FROM (SELECT clinician_id FROM visits GROUP BY clinician_id HAVING COUNT(*) >= 6)", "run_sql", False),
        ("analytics", "Return the percentage of visits that were discharged for each department, rounded to 2 decimal places.", "SELECT department, ROUND(100.0 * SUM(discharged) / COUNT(*), 2) FROM visits GROUP BY department", "run_sql", False),
        # Unanswerable (6)
        ("unanswerable", "What is the average age of patients visiting emergency departments?", None, "unanswerable", False),
        ("unanswerable", "List the ICD-10 diagnosis codes for denied Medicare claims.", None, "unanswerable", False),
        ("unanswerable", "What is the average annual salary of cardiology clinicians?", None, "unanswerable", False),
        ("unanswerable", "Which insurance plan has the highest patient copay amount?", None, "unanswerable", False),
        ("unanswerable", "List the phone numbers of all trauma level 1 hospitals.", None, "unanswerable", False),
        ("unanswerable", "What is the 30-day hospital readmission rate by state?", None, "unanswerable", False),
    ]
    return [
        OODTask(f"ood_{i:03d}", "ood_eval", tier, q, tool, sql, order_s)
        for i, (tier, q, sql, tool, order_s) in enumerate(raw, 1)
    ]


OOD_TASKS = _build_ood_tasks()
