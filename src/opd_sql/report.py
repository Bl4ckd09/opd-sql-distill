"""FDE comparison report across arms: accuracy by tier, latency, and $/1k queries."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from opd_sql.verifier import parse_completion

# Reference pricing assumptions for FDE API-replacement ROI
FRONTIER_API_USD_PER_1K_QUERIES = 6.50  # ~600 in + 150 out tokens on frontier API
SELF_HOSTED_4B_USD_PER_1K_QUERIES = 0.18  # 1x L40S serving ~25 req/s


def summarize_arm(path: Path) -> dict:
    data = json.loads(path.read_text())
    rows = data["results"]
    n = len(rows)
    exact = sum(1 for r in rows if r["exact_match"])
    # Historical flags included recoveries. Never infer format from the score.
    json_pct = recovered_pct = None
    if rows and all(isinstance(row.get("completion"), str) for row in rows):
        parsed = [parse_completion(row["completion"]) for row in rows]
        json_pct = round(100 * sum(item.valid for item in parsed) / n, 1)
        recovered_pct = round(100 * sum(item.recovered for item in parsed) / n, 1)
    sql_rows = [r for r in rows if r["tier"] != "unanswerable"]
    sql_ok = sum(1 for r in sql_rows if r["sql_executed"])
    latencies = sorted(r["latency_ms"] for r in rows)
    p50 = latencies[n // 2] if n else 0.0
    p95 = latencies[min(n - 1, int(n * 0.95))] if n else 0.0

    by_tier: dict[str, str] = {}
    tiers = sorted({r["tier"] for r in rows})
    for t in tiers:
        sub = [r for r in rows if r["tier"] == t]
        acc = sum(1 for r in sub if r["exact_match"]) / len(sub)
        by_tier[t] = f"{acc * 100:.0f}%"

    return {
        "arm": data.get("arm", path.stem),
        "model": data.get("model", ""),
        "n": n,
        "exact_pct": round(100.0 * exact / n, 1) if n else 0.0,
        "json_pct": json_pct,
        "json_recovered_pct": recovered_pct,
        "sql_exec_pct": round(100.0 * sql_ok / len(sql_rows), 1) if sql_rows else 0.0,
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "by_tier": by_tier,
        "gpu_cost_usd": data.get("gpu_cost_usd", 0.0),
    }


def _percentage(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.1f}%"


def render_markdown(results_dir: Path) -> str:
    files = sorted(p for p in results_dir.glob("*.json") if not p.name.startswith("smoke_"))
    if not files:
        return f"No result JSON files found in {results_dir}."

    summaries = [summarize_arm(f) for f in files]
    lines = [
        "| Arm | Exact % | Strict JSON % | Recovered only % | SQL Exec % | p50 ms | p95 ms | GPU $ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['arm']} | {s['exact_pct']:.1f}% | {_percentage(s['json_pct'])} | "
            f"{_percentage(s['json_recovered_pct'])} | "
            f"{s['sql_exec_pct']:.1f}% | {s['p50_ms']:.0f} | {s['p95_ms']:.0f} | ${s['gpu_cost_usd']:.2f} |"
        )
    lines.append("")
    lines.append("### Accuracy by difficulty tier")
    lines.append("")
    tiers = sorted({t for s in summaries for t in s["by_tier"]})
    lines.append("| Arm | " + " | ".join(tiers) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(tiers)) + "|")
    for s in summaries:
        vals = " | ".join(s["by_tier"].get(t, "-") for t in tiers)
        lines.append(f"| {s['arm']} | {vals} |")

    lines.append("")
    lines.append(
        f"FDE cost anchor: Frontier API ~${FRONTIER_API_USD_PER_1K_QUERIES:.2f}/1k queries vs "
        f"self-hosted 1.5B-4B student ~${SELF_HOSTED_4B_USD_PER_1K_QUERIES:.2f}/1k queries "
        f"(~{FRONTIER_API_USD_PER_1K_QUERIES / SELF_HOSTED_4B_USD_PER_1K_QUERIES:.0f}x cheaper)."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/family_v2")
    print(render_markdown(target))
