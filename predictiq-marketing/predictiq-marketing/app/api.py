"""FastAPI service exposing PredictIQ Marketing predictions and CRM action queues.

Run locally with:
  uvicorn app.api:app --reload --port 8000
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query

from src.config import REPORTS_DIR

app = FastAPI(
    title="PredictIQ Marketing API",
    description="Serve customer segments, CLV, churn risk, risk drivers, and prioritized marketing actions.",
    version="1.0.0",
)


def _load_queue() -> list[dict[str, str]]:
    p = REPORTS_DIR / "action_queue.csv"
    if not p.exists():
        raise HTTPException(status_code=503, detail="action_queue.csv not found — run `python3 -m src.run_pipeline` first.")
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@app.get("/health")
def health() -> dict[str, Any]:
    drift_p = REPORTS_DIR / "drift_report.json"
    drift = json.loads(drift_p.read_text(encoding="utf-8")) if drift_p.exists() else {"overall_status": "unknown"}
    return {"status": "ok", "drift_status": drift["overall_status"]}


@app.get("/summary")
def summary() -> dict[str, Any]:
    return {
        "metrics": json.loads((REPORTS_DIR / "model_metrics.json").read_text(encoding="utf-8")),
        "recommendations": json.loads((REPORTS_DIR / "recommendation_summary.json").read_text(encoding="utf-8")),
        "plausibility": json.loads((REPORTS_DIR / "plausibility_report.json").read_text(encoding="utf-8"))["plausibility_checks"],
    }


@app.get("/queue")
def queue(
    priority: str | None = Query(None, description="Filter by priority prefix, e.g. P3_SKINCARE_REPLENISHMENT"),
    case_tag: str | None = Query(None, description="Filter by case_tag, e.g. case1_skincare_45d or case2_90d_silent"),
    limit: int = Query(50, ge=1, le=1000),
) -> list[dict[str, Any]]:
    rows = _load_queue()
    if priority:
        rows = [r for r in rows if r["priority"].startswith(priority)]
    if case_tag:
        rows = [r for r in rows if r["case_tag"] == case_tag]
    rows.sort(key=lambda r: float(r["expected_lift_value"]), reverse=True)
    return rows[:limit]


@app.get("/customers/{customer_id}")
def get_customer(customer_id: str) -> dict[str, Any]:
    for r in _load_queue():
        if r["customer_id"] == customer_id:
            r = dict(r)
            r["top_risk_drivers"] = json.loads(r.pop("top_risk_drivers_json", "[]"))
            return r
    raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")
