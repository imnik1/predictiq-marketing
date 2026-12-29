"""Data & Prediction Drift Monitoring (PSI + KS Statistic).

Compares the reference baseline snapshot (training/val window) against the live
scoring snapshot so operators catch broken tracking pixels, shifting promos,
or changing customer mix BEFORE trusting new marketing lists.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from src.config import DATA_PROCESSED_DIR, DATA_SNAPSHOTS_DIR, REPORTS_DIR, ensure_dirs

MONITOR_FEATURES = [
    ("recency_days", "Recency (days)"),
    ("frequency_180d", "Frequency (180d)"),
    ("monetary_net_total", "Monetary Net ($)"),
    ("promo_order_share", "Promo Order Share"),
    ("is_active_subscriber", "Active Subscriber Rate"),
    ("email_opens_30d", "Email Opens (30d)"),
    ("support_tickets_30d", "Support Tickets (30d)"),
    ("failed_payment_count_90d", "Failed Payments (90d)"),
]


def _psi(ref: list[float], cur: list[float], n_bins: int = 10) -> float:
    """Population Stability Index: <0.10 stable, 0.10-0.25 moderate shift, >0.25 major drift."""
    rs = sorted(ref)
    if len(rs) < 20 or len(cur) < 20:
        return 0.0
    # Quantile edges from reference
    edges = [rs[0] - 1e-6]
    for i in range(1, n_bins):
        val = rs[int(i * len(rs) / n_bins)]
        if val > edges[-1]:
            edges.append(val)
    edges.append(max(rs[-1], max(cur)) + 1e-6)
    if len(edges) <= 2:
        return 0.0

    def _hist_pct(vals: list[float]) -> list[float]:
        cnts = [0] * (len(edges) - 1)
        for v in vals:
            for j in range(len(edges) - 1):
                if edges[j] < v <= edges[j + 1]:
                    cnts[j] += 1
                    break
        n = max(1, len(vals))
        return [max(1e-4, c / n) for c in cnts]

    p = _hist_pct(ref)
    q = _hist_pct(cur)
    return round(sum((qi - pi) * math.log(qi / pi) for pi, qi in zip(p, q)), 4)


def _ks_stat(ref: list[float], cur: list[float]) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (max CDF gap, 0..1) with proper tie handling."""
    a, b = sorted(ref), sorted(cur)
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return 0.0
    i = j = 0
    max_d = 0.0
    while i < na or j < nb:
        if i < na and j < nb:
            v = min(a[i], b[j])
        elif i < na:
            v = a[i]
        else:
            v = b[j]
        while i < na and a[i] == v:
            i += 1
        while j < nb and b[j] == v:
            j += 1
        d = abs(i / na - j / nb)
        if d > max_d:
            max_d = d
    return round(max_d, 4)


def run_monitoring(
    ref_path: Path = DATA_SNAPSHOTS_DIR / "test.csv",
    cur_path: Path = DATA_PROCESSED_DIR / "scored_customers.csv",
) -> dict[str, Any]:
    ensure_dirs()
    with open(ref_path, newline="", encoding="utf-8") as f:
        ref_rows = list(csv.DictReader(f))
    with open(cur_path, newline="", encoding="utf-8") as f:
        cur_rows = list(csv.DictReader(f))

    feature_drift = []
    for col, label in MONITOR_FEATURES:
        rv = [float(r[col]) for r in ref_rows if r.get(col, "") != ""]
        cv = [float(r[col]) for r in cur_rows if r.get(col, "") != ""]
        psi_val = _psi(rv, cv)
        ks_val = _ks_stat(rv, cv)
        status = "Stable" if psi_val < 0.10 else ("Watch" if psi_val < 0.25 else "Drift Alert")
        feature_drift.append({
            "feature": col,
            "label": label,
            "ref_mean": round(sum(rv) / max(1, len(rv)), 3),
            "cur_mean": round(sum(cv) / max(1, len(cv)), 3),
            "psi": psi_val,
            "ks_stat": ks_val,
            "status": status,
        })

    # Null/tracking sanity
    null_alerts = []
    for col, label in MONITOR_FEATURES:
        miss = sum(1 for r in cur_rows if r.get(col, "") == "") / max(1, len(cur_rows))
        if miss > 0.05:
            null_alerts.append({"feature": col, "missing_rate": round(miss, 4)})

    report = {
        "reference_snapshot": "2026-10-31 (test)",
        "current_snapshot": "2026-12-31 (live score)",
        "ref_rows": len(ref_rows),
        "cur_rows": len(cur_rows),
        "features": feature_drift,
        "null_alerts": null_alerts,
        "max_psi": max(f["psi"] for f in feature_drift),
        "overall_status": (
            "Drift Alert" if any(f["status"] == "Drift Alert" for f in feature_drift)
            else ("Watch" if any(f["status"] == "Watch" for f in feature_drift) else "Healthy")
        ),
    }
    with open(REPORTS_DIR / "drift_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    print(json.dumps(run_monitoring(), indent=2))
