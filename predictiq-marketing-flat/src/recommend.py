"""Capability 6: Personalized Marketing Recommendation Engine & Business Rules (P0–P6).

Combines:
  - Item-to-item co-purchase affinity (computed strictly from historical order_items)
  - All 5 predictive model outputs (segment, cycle timing, next category, 12m margin CLV, churn/repeat prob)
  - Strict top-to-bottom priority rules & margin guardrails
  - Deterministic 10% randomized holdout control group (for real A/B incremental lift measurement)

Explicitly handles:
  - Concrete Case #1: 45-day skincare replenishment reminder timed to (cycle - shipping - buffer)
  - Concrete Case #2: 90-day silent customer routing (separates normal long-cycle subscriber vs
                      paused/drifting subscriber vs cancelled/lapsed non-subscriber tiered by CLV)
"""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR, ensure_dirs, load_config

DB_PATH = DATA_PROCESSED_DIR / "predictiq.db"


def _compute_copurchase_affinity(conn: sqlite3.Connection, cutoff_date: str) -> dict[str, dict[str, Any]]:
    """Compute top complementary product pairing per product_id using lift & confidence."""
    orders: dict[str, set[str]] = defaultdict(set)
    sku_names: dict[str, str] = {}
    for oid, pid, sku in conn.execute("""
        SELECT oi.order_id, oi.product_id, oi.sku_name
        FROM order_items oi
        JOIN transactions t ON oi.order_id = t.order_id
        WHERE t.payment_status = 'paid' AND t.order_date <= ?
    """, (cutoff_date,)).fetchall():
        orders[oid].add(pid)
        sku_names[pid] = sku

    n_orders = max(1, len(orders))
    single_cnt: Counter[str] = Counter()
    pair_cnt: Counter[tuple[str, str]] = Counter()
    for pids in orders.values():
        plist = sorted(pids)
        for p in plist:
            single_cnt[p] += 1
        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                pair_cnt[(plist[i], plist[j])] += 1

    best_pair: dict[str, dict[str, Any]] = {}
    for p in single_cnt:
        cands = []
        for (a, b), cnt in pair_cnt.items():
            if cnt < 10:
                continue
            other = b if a == p else (a if b == p else None)
            if other is None:
                continue
            conf = cnt / max(1, single_cnt[p])
            lift = (cnt / n_orders) / max(1e-9, (single_cnt[p] / n_orders) * (single_cnt[other] / n_orders))
            if lift > 1.05:
                cands.append({"product_id": other, "sku_name": sku_names[other], "confidence": round(conf, 3), "lift": round(lift, 2), "co_orders": cnt})
        if cands:
            cands.sort(key=lambda d: (d["lift"], d["confidence"]), reverse=True)
            best_pair[p] = cands[0]
    return best_pair


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(q * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def _in_holdout(customer_id: str, pct: float) -> bool:
    h = int(hashlib.md5(customer_id.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 1000) < int(pct * 1000)


def decide_action(
    row: dict[str, Any],
    clv_p60: float,
    clv_p80: float,
    affinity: dict[str, dict[str, Any]],
    rules: dict[str, Any],
) -> dict[str, Any]:
    """Apply P0–P6 prioritized recommendation logic for one customer row."""
    cid = row["customer_id"]
    opt_in = int(float(row["marketing_opt_in"]))
    recency = float(row["recency_days"])
    is_sub = int(float(row["is_active_subscriber"])) == 1
    cancelled_before = int(float(row["cancelled_before_t0"])) == 1
    cadence = int(float(row["billing_cadence_days"])) if is_sub else 0
    failed_90 = int(float(row["failed_payment_count_90d"]))
    ever_paused = int(float(row["ever_paused_flag"]))
    tickets_30 = int(float(row["support_tickets_30d"]))
    churn_p = float(row["churn_prob_60d"])
    repeat_p = float(row["repeat_prob_60d"])
    clv = float(row["total_clv_12m"])
    p_alive = float(row["p_alive_nonsub"])
    promo_share = float(row["promo_order_share"])
    sk_orders = int(float(row["skincare_orders"]))
    sk_rec = float(row["skincare_recency_days"])
    sk_cycle = float(row["predicted_cycle_days"])
    last_pid = row.get("last_product_id", "")
    next_cat = row.get("next_top_category", "skincare_serum")

    lead_total = float(rules["shipping_lead_time_days"]) + float(rules["reminder_buffer_days"])
    trigger_day = max(14.0, sk_cycle - lead_total)
    recent_suppress = float(rules["recent_purchase_suppress_days"])
    silent_days = float(rules["silent_lapse_days"])
    disc_only_thresh = float(rules["discount_only_share_threshold"])
    high_churn_thresh = float(rules["high_churn_threshold"])

    cross_sell = affinity.get(last_pid, {}).get("sku_name", f"Top {next_cat.replace('_', ' ')} pick")
    cross_lift = affinity.get(last_pid, {}).get("lift", 1.0)

    # Holdout control check (except P1 transactional payment recovery!)
    holdout = _in_holdout(cid, float(rules["holdout_control_pct"]))

    # P1 — Involuntary Churn (failed payment recovery — transactional, bypasses promo holdout!)
    if is_sub and failed_90 > 0:
        return {
            "priority": "P1_PAYMENT_RECOVERY",
            "action_name": "Payment Recovery Flow (Card Update)",
            "offer": "0% discount (update card link)",
            "channel": "Email + SMS (within 24h)",
            "case_tag": "involuntary_churn",
            "expected_lift_value": round(clv * float(rules["assumed_save_rate_payment"]) - float(rules["contact_cost_sms"]), 2),
            "contact_cost": float(rules["contact_cost_sms"]),
            "holdout_flag": 0,
            "recommended_sku": row.get("plan_name", "Subscription"),
            "rationale": f"Active subscriber with {failed_90} failed renewal payment(s) in last 90d. Never discount involuntary churn.",
        }

    # P0 — Global Suppressions
    if opt_in == 0:
        return {
            "priority": "P0_SUPPRESSED_OPTOUT",
            "action_name": "Suppress (Unsubscribed / Opt-Out)",
            "offer": "None",
            "channel": "None",
            "case_tag": "suppression",
            "expected_lift_value": 0.0,
            "contact_cost": 0.0,
            "holdout_flag": 0,
            "recommended_sku": "",
            "rationale": "Customer opted out of marketing communications.",
        }
    if recency <= recent_suppress:
        return {
            "priority": "P0_SUPPRESSED_RECENT",
            "action_name": "Suppress (Purchased <=3 Days Ago)",
            "offer": "None",
            "channel": "None",
            "case_tag": "suppression",
            "expected_lift_value": 0.0,
            "contact_cost": 0.0,
            "holdout_flag": 0,
            "recommended_sku": "",
            "rationale": f"Last paid order was {int(recency)}d ago; avoid over-messaging immediately post-purchase.",
        }
    if holdout:
        return {
            "priority": "P0_HOLDOUT_CONTROL",
            "action_name": "Holdout Control Group (10% A/B)",
            "offer": "None (measurement baseline)",
            "channel": "None",
            "case_tag": "ab_holdout",
            "expected_lift_value": 0.0,
            "contact_cost": 0.0,
            "holdout_flag": 1,
            "recommended_sku": "",
            "rationale": "Randomly assigned to 10% control group to measure true incremental retention & revenue lift.",
        }

    # P2 — Proactive High-Value Churn Save (active subscribers at elevated risk)
    if is_sub and (churn_p >= high_churn_thresh or (recency >= silent_days and cadence < 90)) and clv >= clv_p60:
        if tickets_30 > 0:
            offer = "Priority human CS check-in + replacement/credit"
            cost = float(rules["contact_cost_cs_call"])
            ch = "Support Outreach (CS Queue)"
            why = f"High-CLV subscriber (${clv:.0f}) at {churn_p:.0%} 60d churn risk with {tickets_30} recent support ticket(s)."
        elif ever_paused > 0:
            offer = "Cadence shift offer (pause / switch 30->45 or 60d)"
            cost = float(rules["contact_cost_email"])
            ch = "Email (personalized)"
            why = f"High-CLV subscriber (${clv:.0f}) previously paused; likely product surplus rather than price."
        elif promo_share >= 0.55:
            offer = f"{int(rules['max_save_discount_pct']*100)}% off next cycle (margin-capped)"
            cost = float(rules["contact_cost_sms"])
            ch = "Email + SMS"
            why = f"High-CLV price-sensitive subscriber (${clv:.0f}) at {churn_p:.0%} 60d churn risk."
        else:
            offer = "Free travel-size add-on + routine check-in"
            cost = float(rules["contact_cost_email"])
            ch = "Email (personalized)"
            why = f"High-CLV subscriber (${clv:.0f}) at {churn_p:.0%} 60d churn risk; value-add preserves margin."
        return {
            "priority": "P2_CHURN_SAVE_HIGH_CLV",
            "action_name": "Proactive Subscriber Save",
            "offer": offer,
            "channel": ch,
            "case_tag": "case2_90d_silent_sub" if recency >= silent_days else "churn_save",
            "expected_lift_value": round(max(0.0, clv * float(rules["assumed_save_rate_churn_high_clv"]) * churn_p - cost), 2),
            "contact_cost": cost,
            "holdout_flag": 0,
            "recommended_sku": cross_sell,
            "rationale": why,
        }

    # P3 — Case #1: Timed Skincare Replenishment Reminder (cycle - shipping - buffer)
    if sk_orders >= 1 and trigger_day <= sk_rec <= sk_cycle + 18:
        # Don't nag active 45-day subscribers whose auto-ship is already coming!
        if is_sub and cadence == 45:
            return {
                "priority": "P3_REPLENISH_SUB_CROSSSELL",
                "action_name": "Upcoming Auto-Ship Cross-Sell",
                "offer": "0% discount (pair add-on with shipment)",
                "channel": "Email (pre-renewal)",
                "case_tag": "case1_skincare_45d_sub",
                "expected_lift_value": round(18.0 * float(rules["assumed_replenish_lift_rate"]) - float(rules["contact_cost_email"]), 2),
                "contact_cost": float(rules["contact_cost_email"]),
                "holdout_flag": 0,
                "recommended_sku": cross_sell,
                "rationale": f"Active 45d skincare subscriber (auto-ship suppressed refill nag); suggest paired item (lift {cross_lift}x).",
            }
        offer = "10% nudge (deal-sensitive buyer)" if promo_share >= disc_only_thresh else "0% discount (convenience reorder / Auto-Ship 10%)"
        cost = float(rules["contact_cost_sms"]) if sk_rec >= sk_cycle else float(rules["contact_cost_email"])
        ch = "Email + SMS (overdue)" if sk_rec >= sk_cycle else f"Email (Day {int(trigger_day)} reminder)"
        return {
            "priority": "P3_SKINCARE_REPLENISHMENT",
            "action_name": "Skincare Replenishment Reminder",
            "offer": offer,
            "channel": ch,
            "case_tag": "case1_skincare_45d",
            "expected_lift_value": round(32.0 * float(rules["assumed_replenish_lift_rate"]) - cost, 2),
            "contact_cost": cost,
            "holdout_flag": 0,
            "recommended_sku": row.get("last_sku_name") or "Vitamin C Brightening Serum 50ml",
            "rationale": (
                f"Estimated cycle={sk_cycle:.1f}d (smoothed); last skincare order {int(sk_rec)}d ago. "
                f"Send window opens Day {int(trigger_day)} ({int(rules['shipping_lead_time_days'])}d ship + "
                f"{int(rules['reminder_buffer_days'])}d buffer). Orders={sk_orders}."
            ),
        }

    # P4 — Case #2: 90-Day Silent Customer Routing (strictly distinguish sub vs cancelled vs lapsed!)
    if recency >= silent_days:
        if is_sub and cadence >= 90:
            return {
                "priority": "P0_SUPPRESSED_NORMAL_CYCLE",
                "action_name": "Suppress (Normal 90d Plan Cycle)",
                "offer": "None",
                "channel": "None",
                "case_tag": "case2_90d_normal_sub",
                "expected_lift_value": 0.0,
                "contact_cost": 0.0,
                "holdout_flag": 0,
                "recommended_sku": "",
                "rationale": "Silent 90+ days, but active on a 90d billing cycle — NOT churned.",
            }
        if clv >= clv_p60 or p_alive >= 0.35:
            status_lbl = "Cancelled subscriber" if cancelled_before else "Lapsed buyer"
            offer = f"{int(rules['winback_discount_pct']*100)}% win-back bundle (margin-capped)"
            cost = float(rules["contact_cost_sms"])
            return {
                "priority": "P4_WINBACK_90D_HIGH_CLV",
                "action_name": "90-Day Silent Win-Back (Tier 1)",
                "offer": offer,
                "channel": "3-Step Drip (Day 90/97/104)",
                "case_tag": "case2_90d_silent",
                "expected_lift_value": round(max(0.0, clv * float(rules["assumed_winback_rate_high_clv"]) - cost), 2),
                "contact_cost": cost,
                "holdout_flag": 0,
                "recommended_sku": cross_sell,
                "rationale": f"{status_lbl} silent {int(recency)}d; CLV=${clv:.0f}, P(Alive)={p_alive:.0%}. Worth targeted win-back.",
            }
        if clv >= clv_p60 * 0.45:
            return {
                "priority": "P4_WINBACK_90D_MID_CLV",
                "action_name": "90-Day Silent Win-Back (Tier 2)",
                "offer": "Free shipping / 10% off bundle",
                "channel": "Email (low-cost 2-step)",
                "case_tag": "case2_90d_silent",
                "expected_lift_value": round(max(0.0, clv * 0.05 - float(rules["contact_cost_email"])), 2),
                "contact_cost": float(rules["contact_cost_email"]),
                "holdout_flag": 0,
                "recommended_sku": cross_sell,
                "rationale": f"Silent {int(recency)}d with moderate CLV (${clv:.0f}); low-cost automated nudge only.",
            }
        return {
            "priority": "P4_SUNSET_LOW_CLV",
            "action_name": "Sunset / Low-Cost Check (Protect Margin)",
            "offer": "No discount (avoid unprofitable spend)",
            "channel": "Quarterly sunset email",
            "case_tag": "case2_90d_silent_sunset",
            "expected_lift_value": 0.0,
            "contact_cost": 0.0,
            "holdout_flag": 0,
            "recommended_sku": "",
            "rationale": f"Silent {int(recency)}d, low CLV (${clv:.0f}), P(Alive)={p_alive:.0%}. Protect margin & sender reputation.",
        }

    # P5 — VIP Loyalty & Cross-Sell (healthy high-value customers)
    if churn_p < 0.28 and clv >= clv_p80 and repeat_p >= 0.35:
        return {
            "priority": "P5_VIP_CROSSSELL_LOYALTY",
            "action_name": "VIP Early Access / Cross-Sell",
            "offer": "Value-add sample / Referral reward (0% disc)",
            "channel": "Email / In-App",
            "case_tag": "vip_growth",
            "expected_lift_value": round(24.0 * 0.12 - float(rules["contact_cost_email"]), 2),
            "contact_cost": float(rules["contact_cost_email"]),
            "holdout_flag": 0,
            "recommended_sku": cross_sell,
            "rationale": f"Healthy VIP (${clv:.0f} CLV, {churn_p:.0%} churn risk). Suggest co-purchased '{cross_sell}' ({cross_lift}x lift).",
        }

    # P6 — Discount-Only Guardrail
    if promo_share >= disc_only_thresh:
        return {
            "priority": "P6_PROMO_WINDOW_ONLY",
            "action_name": "Hold for Scheduled Promo Window",
            "offer": "No off-cycle coupon (promo catalog only)",
            "channel": "Promo-calendar blasts only",
            "case_tag": "margin_guardrail",
            "expected_lift_value": 0.0,
            "contact_cost": 0.0,
            "holdout_flag": 0,
            "recommended_sku": cross_sell,
            "rationale": f"{promo_share:.0%} of orders used discounts. Avoid training further off-cycle discounting.",
        }

    # Default Nurture
    return {
        "priority": "P6_STANDARD_NURTURE",
        "action_name": "Standard Content & Routine Nurture",
        "offer": "0% discount (education / review request)",
        "channel": "Monthly newsletter",
        "case_tag": "nurture",
        "expected_lift_value": 0.50,
        "contact_cost": float(rules["contact_cost_email"]),
        "holdout_flag": 0,
        "recommended_sku": cross_sell,
        "rationale": f"Stable customer (churn risk {churn_p:.0%}, CLV ${clv:.0f}); maintain engagement without unnecessary discounts.",
    }


def run_recommendations(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    ensure_dirs()
    cfg = cfg or load_config()
    rules = cfg["business_rules"]
    scoring_date = cfg["snapshots"]["scoring_date"]

    conn = sqlite3.connect(DB_PATH)
    affinity = _compute_copurchase_affinity(conn, scoring_date)
    conn.close()

    scored_path = DATA_PROCESSED_DIR / "scored_customers.csv"
    with open(scored_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    clvs = sorted(float(r["total_clv_12m"]) for r in rows)
    clv_p60 = _percentile(clvs, float(rules["high_clv_percentile"]))
    clv_p80 = _percentile(clvs, float(rules["vip_clv_percentile"]))

    action_rows = []
    priority_counts: Counter[str] = Counter()
    priority_lift: dict[str, float] = defaultdict(float)
    priority_cost: dict[str, float] = defaultdict(float)
    case_counts: Counter[str] = Counter()

    for r in rows:
        dec = decide_action(r, clv_p60, clv_p80, affinity, rules)
        priority_counts[dec["priority"]] += 1
        priority_lift[dec["priority"]] += dec["expected_lift_value"]
        priority_cost[dec["priority"]] += dec["contact_cost"]
        case_counts[dec["case_tag"]] += 1
        action_rows.append({
            "customer_id": r["customer_id"],
            "segment": r["segment"],
            "is_active_subscriber": r["is_active_subscriber"],
            "plan_name": r["plan_name"],
            "recency_days": r["recency_days"],
            "skincare_orders": r["skincare_orders"],
            "skincare_recency_days": r["skincare_recency_days"],
            "predicted_cycle_days": r["predicted_cycle_days"],
            "promo_order_share": r["promo_order_share"],
            "total_clv_12m": r["total_clv_12m"],
            "churn_prob_60d": r["churn_prob_60d"],
            "repeat_prob_60d": r["repeat_prob_60d"],
            "p_alive_nonsub": r["p_alive_nonsub"],
            "priority": dec["priority"],
            "action_name": dec["action_name"],
            "offer": dec["offer"],
            "channel": dec["channel"],
            "recommended_sku": dec["recommended_sku"],
            "expected_lift_value": dec["expected_lift_value"],
            "contact_cost": dec["contact_cost"],
            "holdout_flag": dec["holdout_flag"],
            "case_tag": dec["case_tag"],
            "rationale": dec["rationale"],
            "top_risk_drivers_json": r["top_risk_drivers_json"],
            "surv_30d": r["surv_30d"],
            "surv_60d": r["surv_60d"],
            "surv_90d": r["surv_90d"],
            "surv_180d": r["surv_180d"],
            "next_top_category": r["next_top_category"],
            "acquisition_channel": r["acquisition_channel"],
        })

    out_csv = REPORTS_DIR / "action_queue.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(action_rows[0].keys()))
        w.writeheader()
        w.writerows(action_rows)

    summary = {
        "clv_p60_threshold": round(clv_p60, 2),
        "clv_p80_threshold": round(clv_p80, 2),
        "total_customers": len(action_rows),
        "total_expected_incremental_margin_usd": round(sum(priority_lift.values()), 2),
        "total_estimated_contact_cost_usd": round(sum(priority_cost.values()), 2),
        "priority_breakdown": [
            {
                "priority": p,
                "customers": cnt,
                "expected_lift_usd": round(priority_lift[p], 2),
                "contact_cost_usd": round(priority_cost[p], 2),
            }
            for p, cnt in sorted(priority_counts.items())
        ],
        "case_counts": dict(case_counts),
        "copurchase_affinity": affinity,
    }
    with open(REPORTS_DIR / "recommendation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    s = run_recommendations()
    print(json.dumps({
        "total_customers": s["total_customers"],
        "expected_lift_usd": s["total_expected_incremental_margin_usd"],
        "case_counts": s["case_counts"],
    }, indent=2))
