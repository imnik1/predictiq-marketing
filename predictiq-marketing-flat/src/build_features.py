"""Point-in-time safe SQL feature engineering pipeline (SQLite 3.45 window functions).

Every feature for snapshot date T0 is computed strictly from records with date <= T0.
Labels are computed strictly from records in (T0, T0 + horizon].
Hidden simulator column `true_archetype` and post-event column `cancel_reason`
are NEVER queried into feature tables.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.config import DATA_PROCESSED_DIR, DATA_SNAPSHOTS_DIR, REPORTS_DIR, ensure_dirs, load_config

DB_PATH = DATA_PROCESSED_DIR / "predictiq.db"

FEATURE_COLS = [
    "recency_days",
    "frequency_90d",
    "frequency_180d",
    "frequency_all",
    "manual_frequency_all",
    "monetary_net_total",
    "gross_margin_total",
    "aov_mean",
    "ipi_median_days",
    "ipi_std_days",
    "ipi_cv",
    "has_repeat_manual",
    "skincare_orders",
    "skincare_recency_days",
    "skincare_cycle_days",
    "skincare_days_overdue",
    "promo_order_share",
    "avg_discount_pct",
    "full_price_orders",
    "is_active_subscriber",
    "is_ever_subscriber",
    "tenure_days",
    "completed_renewals",
    "billing_cadence_days",
    "days_to_next_renewal",
    "failed_payment_count_90d",
    "ever_paused_flag",
    "addon_order_ratio",
    "email_opens_30d",
    "email_opens_prev60d_avg",
    "email_open_trend",
    "email_clicks_30d",
    "web_visits_30d",
    "cart_abandons_30d",
    "support_tickets_30d",
    "days_since_signup",
    "btyd_frequency",
    "btyd_recency_t",
    "btyd_age_T",
]

CATEGORIES = ["skincare_serum", "skincare_cleanser", "moisturizer", "supplement", "gift_set"]


def _median_safe(vals: list[float], default: float) -> float:
    return float(statistics.median(vals)) if vals else default


def _std_safe(vals: list[float]) -> float:
    return float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0


def build_snapshot_rows(
    conn: sqlite3.Connection,
    t0_str: str,
    cfg: dict[str, Any],
    include_labels: bool = True,
) -> list[dict[str, Any]]:
    """Build one feature (+ optional future-window label) row per customer active on/before T0."""
    t0 = dt.date.fromisoformat(t0_str)
    churn_h = int(cfg["snapshots"]["churn_horizon_days"])
    lapse_h = int(cfg["snapshots"]["lapse_horizon_days"])
    repeat_h = int(cfg["snapshots"]["repeat_horizon_days"])
    default_sk_cycle = float(cfg["business_rules"]["default_skincare_cycle_days"])

    t0_churn_end = (t0 + dt.timedelta(days=churn_h)).isoformat()
    t0_lapse_end = (t0 + dt.timedelta(days=lapse_h)).isoformat()
    t0_repeat_end = (t0 + dt.timedelta(days=repeat_h)).isoformat()

    # 1. Customers eligible as of T0 (exclude true_archetype!)
    customers = {}
    for cid, signup, ch, reg, age, opt_in in conn.execute("""
        SELECT customer_id, signup_date, acquisition_channel, region, age_band, marketing_opt_in
        FROM customers
        WHERE signup_date <= ?
    """, (t0_str,)).fetchall():
        s_dt = dt.date.fromisoformat(signup)
        customers[cid] = {
            "customer_id": cid,
            "snapshot_date": t0_str,
            "signup_date": signup,
            "acquisition_channel": ch,
            "region": reg,
            "age_band": age,
            "marketing_opt_in": int(opt_in),
            "days_since_signup": (t0 - s_dt).days,
        }

    # 2. Subscriptions strictly as known at T0 (cancel_date > T0 means STILL ACTIVE at T0!)
    subs_by_cust: dict[str, dict[str, Any]] = {}
    future_cancel_set: set[str] = set()
    for cid, plan_name, cadence, price, start_d, cancel_d, paused_cyc, auto_ren in conn.execute("""
        SELECT customer_id, plan_name, billing_cadence_days, plan_price, start_date,
               cancel_date, paused_cycles, auto_renew
        FROM subscriptions
        WHERE start_date <= ?
    """, (t0_str,)).fetchall():
        # Point-in-time active status: NOT cancelled on or before T0
        is_active = 1 if (cancel_d is None or cancel_d > t0_str) else 0
        s_dt = dt.date.fromisoformat(start_d)
        tenure = (t0 - s_dt).days if is_active else (dt.date.fromisoformat(cancel_d) - s_dt).days
        # Compute next expected billing date from start_date + cadence multiples <= T0
        if is_active:
            cycles_elapsed = max(0, (t0 - s_dt).days // cadence)
            next_bill = s_dt + dt.timedelta(days=(cycles_elapsed + 1) * cadence)
            days_to_next = (next_bill - t0).days
        else:
            days_to_next = -1

        subs_by_cust[cid] = {
            "is_active_subscriber": is_active,
            "is_ever_subscriber": 1,
            "plan_name": plan_name,
            "billing_cadence_days": int(cadence),
            "plan_price": float(price),
            "tenure_days": max(0, tenure),
            "days_to_next_renewal": days_to_next,
            "paused_cycles_total": int(paused_cyc),
            "auto_renew_at_t0": is_active,  # active sub auto-renews as of T0
            "cancelled_before_t0": 1 if (cancel_d is not None and cancel_d <= t0_str) else 0,
            "cancel_date_past": cancel_d if (cancel_d is not None and cancel_d <= t0_str) else "",
        }
        if include_labels and is_active and cancel_d is not None and t0_str < cancel_d <= t0_churn_end:
            future_cancel_set.add(cid)

    # 3. Transactions strictly <= T0 (past features)
    d90 = (t0 - dt.timedelta(days=90)).isoformat()
    d180 = (t0 - dt.timedelta(days=180)).isoformat()

    txns_paid_dates: dict[str, list[dt.date]] = defaultdict(list)
    manual_dates: dict[str, list[dt.date]] = defaultdict(list)
    txns_stats: dict[str, dict[str, float]] = defaultdict(lambda: {
        "freq_all": 0, "freq_90": 0, "freq_180": 0, "manual_all": 0, "addon_all": 0,
        "renewals": 0, "monetary": 0.0, "cogs": 0.0, "promo_cnt": 0, "disc_pct_sum": 0.0,
        "full_price_cnt": 0, "failed_90": 0, "last_paid_max": "",
        "first_manual_date": None, "last_manual_date": None,
        "manual_monetary": 0.0, "manual_margin": 0.0, "max_event_dt": "",
    })

    for cid, odate_s, otype, gross, disc, promo_f, net_rev, cogs, pstatus in conn.execute("""
        SELECT customer_id, order_date, order_type, gross_amount, discount_amount,
               promo_flag, net_revenue, cogs, payment_status
        FROM transactions
        WHERE order_date <= ?
        ORDER BY order_date ASC
    """, (t0_str,)).fetchall():
        st = txns_stats[cid]
        if odate_s > st["max_event_dt"]:
            st["max_event_dt"] = odate_s
        if pstatus == "failed":
            if odate_s >= d90:
                st["failed_90"] += 1
            continue
        if pstatus != "paid":
            continue

        o_dt = dt.date.fromisoformat(odate_s)
        st["freq_all"] += 1
        if odate_s >= d90:
            st["freq_90"] += 1
        if odate_s >= d180:
            st["freq_180"] += 1
        st["monetary"] += float(net_rev)
        st["cogs"] += float(cogs)
        st["promo_cnt"] += int(promo_f)
        if int(promo_f) == 0:
            st["full_price_cnt"] += 1
        if float(gross) > 0:
            st["disc_pct_sum"] += float(disc) / float(gross)
        st["last_paid_max"] = odate_s
        txns_paid_dates[cid].append(o_dt)

        if otype == "subscription_renewal":
            st["renewals"] += 1
        else:
            st["manual_all"] += 1
            if otype == "add_on":
                st["addon_all"] += 1
            manual_dates[cid].append(o_dt)
            st["manual_monetary"] += float(net_rev)
            st["manual_margin"] += float(net_rev) - float(cogs)
            if st["first_manual_date"] is None:
                st["first_manual_date"] = o_dt
            st["last_manual_date"] = o_dt

    # 4. Order items strictly <= T0 (skincare replenishment & category history)
    skincare_dates: dict[str, list[dt.date]] = defaultdict(list)
    cat_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    last_prod_by_cust: dict[str, tuple[str, str]] = {}

    for cid, odate_s, otype, pid, cat, sku in conn.execute("""
        SELECT t.customer_id, t.order_date, t.order_type, oi.product_id, oi.category, oi.sku_name
        FROM transactions t
        JOIN order_items oi ON t.order_id = oi.order_id
        WHERE t.order_date <= ? AND t.payment_status = 'paid'
        ORDER BY t.order_date ASC
    """, (t0_str,)).fetchall():
        cat_counts[cid][cat] += 1
        last_prod_by_cust[cid] = (pid, sku)
        if cat in ("skincare_serum", "skincare_cleanser", "moisturizer") and otype in ("one_off", "add_on"):
            o_dt = dt.date.fromisoformat(odate_s)
            if not skincare_dates[cid] or skincare_dates[cid][-1] != o_dt:
                skincare_dates[cid].append(o_dt)

    # 5. Behavioural events strictly <= T0 (last 30d vs prior 60d trend!)
    d30 = (t0 - dt.timedelta(days=30)).isoformat()
    ev_stats: dict[str, dict[str, int]] = defaultdict(lambda: {
        "open_30": 0, "open_prev60": 0, "click_30": 0,
        "visit_30": 0, "cart_30": 0, "ticket_30": 0, "pause_hist": 0,
    })
    for cid, edate_s, etype in conn.execute("""
        SELECT customer_id, event_date, event_type
        FROM events
        WHERE event_date <= ? AND (event_date >= ? OR event_type = 'pause_click')
    """, (t0_str, d90)).fetchall():
        es = ev_stats[cid]
        if etype == "pause_click":
            es["pause_hist"] = 1
        elif etype == "email_open":
            if edate_s >= d30:
                es["open_30"] += 1
            else:
                es["open_prev60"] += 1
        elif etype == "email_click" and edate_s >= d30:
            es["click_30"] += 1
        elif etype == "web_visit" and edate_s >= d30:
            es["visit_30"] += 1
        elif etype == "cart_abandon" and edate_s >= d30:
            es["cart_30"] += 1
        elif etype == "support_ticket" and edate_s >= d30:
            es["ticket_30"] += 1

    # 6. Future-window labels strictly in (T0, T0 + H]
    future_any_paid_90: set[str] = set()
    future_manual_60: set[str] = set()
    future_manual_rev_365: dict[str, float] = defaultdict(float)
    future_cat_60: dict[str, set[str]] = defaultdict(set)
    future_first_manual_gap: dict[str, int] = {}

    if include_labels:
        for cid, odate_s, otype, net_rev in conn.execute("""
            SELECT customer_id, order_date, order_type, net_revenue
            FROM transactions
            WHERE order_date > ? AND order_date <= ? AND payment_status = 'paid'
            ORDER BY order_date ASC
        """, (t0_str, (t0 + dt.timedelta(days=365)).isoformat())).fetchall():
            if odate_s <= t0_lapse_end:
                future_any_paid_90.add(cid)
            if otype in ("one_off", "add_on"):
                if odate_s <= t0_repeat_end:
                    future_manual_60.add(cid)
                future_manual_rev_365[cid] += float(net_rev)
                if cid not in future_first_manual_gap and manual_dates.get(cid):
                    last_m = manual_dates[cid][-1]
                    gap = (dt.date.fromisoformat(odate_s) - last_m).days
                    if 7 <= gap <= 180:
                        future_first_manual_gap[cid] = gap

        for cid, cat in conn.execute("""
            SELECT DISTINCT t.customer_id, oi.category
            FROM transactions t
            JOIN order_items oi ON t.order_id = oi.order_id
            WHERE t.order_date > ? AND t.order_date <= ? AND t.payment_status = 'paid'
        """, (t0_str, t0_repeat_end)).fetchall():
            future_cat_60[cid].add(cat)

    # Assemble rows
    rows: list[dict[str, Any]] = []
    for cid, base in customers.items():
        st = txns_stats[cid]
        sub = subs_by_cust.get(cid, {
            "is_active_subscriber": 0, "is_ever_subscriber": 0,
            "plan_name": "None", "billing_cadence_days": 0, "plan_price": 0.0,
            "tenure_days": 0, "days_to_next_renewal": -1, "paused_cycles_total": 0,
            "auto_renew_at_t0": 0, "cancelled_before_t0": 0, "cancel_date_past": "",
        })
        es = ev_stats[cid]

        freq = int(st["freq_all"])
        if freq == 0 and sub["is_active_subscriber"] == 0:
            # No paid activity yet and no active sub as of T0
            continue

        recency = (t0 - dt.date.fromisoformat(st["last_paid_max"])).days if st["last_paid_max"] else base["days_since_signup"]
        # Unique dates for inter-purchase intervals
        u_dates = sorted(set(manual_dates[cid]))
        all_gaps = [(u_dates[i] - u_dates[i - 1]).days for i in range(1, len(u_dates)) if (u_dates[i] - u_dates[i - 1]).days >= 5]
        ipi_med = _median_safe(all_gaps, default_sk_cycle)
        ipi_mean = float(statistics.mean(all_gaps)) if all_gaps else default_sk_cycle
        ipi_std = _std_safe(all_gaps)
        ipi_cv = (ipi_std / ipi_med) if (all_gaps and ipi_med > 0) else 1.0

        # Skincare-specific replenishment cycle (Empirical Bayes shrink to 45d global prior!)
        sk_dates = skincare_dates[cid]
        sk_gaps = [(sk_dates[i] - sk_dates[i - 1]).days for i in range(1, len(sk_dates)) if 7 <= (sk_dates[i] - sk_dates[i - 1]).days <= 140]
        sk_rec = (t0 - sk_dates[-1]).days if sk_dates else 999
        n_sk = len(sk_gaps)
        if n_sk > 0:
            raw_sk_med = _median_safe(sk_gaps, default_sk_cycle)
            # Shrinkage weight: prior strength m=2.5 orders toward 45d
            sk_cycle = (n_sk * raw_sk_med + 2.5 * default_sk_cycle) / (n_sk + 2.5)
        else:
            sk_cycle = default_sk_cycle
        sk_overdue = (sk_rec - sk_cycle) if sk_dates else -999.0

        # BTYD summary stats for manual/non-contractual stream (weekly units for stability)
        if st["first_manual_date"] is not None:
            btyd_x = max(0, len(u_dates) - 1)
            btyd_tx = (u_dates[-1] - u_dates[0]).days / 7.0
            btyd_T = max(0.5, (t0 - u_dates[0]).days / 7.0)
            avg_manual_margin = st["manual_margin"] / max(1, st["manual_all"])
        else:
            btyd_x = 0
            btyd_tx = 0.0
            btyd_T = max(0.5, base["days_since_signup"] / 7.0)
            avg_manual_margin = 0.0

        open_prev_avg = es["open_prev60"] / 2.0  # per-30-day average
        top_cat = max(cat_counts[cid].items(), key=lambda kv: kv[1])[0] if cat_counts[cid] else "none"
        last_pid, last_sku = last_prod_by_cust.get(cid, ("", ""))

        row = {
            **base,
            "recency_days": recency,
            "frequency_90d": int(st["freq_90"]),
            "frequency_180d": int(st["freq_180"]),
            "frequency_all": freq,
            "manual_frequency_all": int(st["manual_all"]),
            "monetary_net_total": round(st["monetary"], 2),
            "gross_margin_total": round(st["monetary"] - st["cogs"], 2),
            "aov_mean": round(st["monetary"] / max(1, freq), 2),
            "ipi_median_days": round(ipi_med, 1),
            "ipi_mean_days": round(ipi_mean, 1),
            "ipi_std_days": round(ipi_std, 1),
            "ipi_cv": round(ipi_cv, 3),
            "has_repeat_manual": 1 if len(all_gaps) >= 1 else 0,
            "skincare_orders": len(sk_dates),
            "skincare_recency_days": sk_rec,
            "skincare_cycle_days": round(sk_cycle, 1),
            "skincare_days_overdue": round(sk_overdue, 1),
            "promo_order_share": round(st["promo_cnt"] / max(1, freq), 3),
            "avg_discount_pct": round(st["disc_pct_sum"] / max(1, freq), 3),
            "full_price_orders": int(st["full_price_cnt"]),
            "is_active_subscriber": sub["is_active_subscriber"],
            "is_ever_subscriber": sub["is_ever_subscriber"],
            "plan_name": sub["plan_name"],
            "tenure_days": sub["tenure_days"],
            "completed_renewals": int(st["renewals"]),
            "billing_cadence_days": sub["billing_cadence_days"],
            "plan_price": sub["plan_price"],
            "days_to_next_renewal": sub["days_to_next_renewal"],
            "failed_payment_count_90d": int(st["failed_90"]),
            "ever_paused_flag": 1 if es["pause_hist"] == 1 or sub["paused_cycles_total"] > 0 else 0,
            "cancelled_before_t0": sub["cancelled_before_t0"],
            "addon_order_ratio": round(st["addon_all"] / max(1, freq), 3),
            "email_opens_30d": es["open_30"],
            "email_opens_prev60d_avg": round(open_prev_avg, 2),
            "email_open_trend": round(es["open_30"] - open_prev_avg, 2),
            "email_clicks_30d": es["click_30"],
            "web_visits_30d": es["visit_30"],
            "cart_abandons_30d": es["cart_30"],
            "support_tickets_30d": es["ticket_30"],
            "btyd_frequency": btyd_x,
            "btyd_recency_t": round(btyd_tx, 3),
            "btyd_age_T": round(btyd_T, 3),
            "avg_manual_margin": round(avg_manual_margin, 2),
            "top_category": top_cat,
            "last_product_id": last_pid,
            "last_sku_name": last_sku,
            "max_feature_date": st["max_event_dt"] or base["signup_date"],
        }

        if include_labels:
            row["label_churn_60d"] = 1 if cid in future_cancel_set else 0
            row["label_lapse_90d"] = 0 if cid in future_any_paid_90 else 1
            row["label_repeat_60d"] = 1 if cid in future_manual_60 else 0
            row["label_manual_rev_365"] = round(future_manual_rev_365.get(cid, 0.0), 2)
            row["label_next_manual_gap"] = future_first_manual_gap.get(cid, -1)
            for cat in CATEGORIES:
                row[f"label_cat_{cat}"] = 1 if cat in future_cat_60.get(cid, set()) else 0

        rows.append(row)
    return rows


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def build_all_snapshots(db_path: Path = DB_PATH, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    ensure_dirs()
    cfg = cfg or load_config()
    conn = sqlite3.connect(db_path)

    snap_cfg = cfg["snapshots"]
    train_rows: list[dict[str, Any]] = []
    for d in snap_cfg["train_dates"]:
        part = build_snapshot_rows(conn, d, cfg, include_labels=True)
        train_rows.extend(part)
        print(f"  train snapshot {d}: {len(part):,} rows")

    val_rows = build_snapshot_rows(conn, snap_cfg["val_date"], cfg, include_labels=True)
    test_rows = build_snapshot_rows(conn, snap_cfg["test_date"], cfg, include_labels=True)
    score_rows = build_snapshot_rows(conn, snap_cfg["scoring_date"], cfg, include_labels=False)
    conn.close()

    print(f"  val   snapshot {snap_cfg['val_date']}: {len(val_rows):,} rows")
    print(f"  test  snapshot {snap_cfg['test_date']}: {len(test_rows):,} rows")
    print(f"  score snapshot {snap_cfg['scoring_date']}: {len(score_rows):,} rows")

    _write_csv(DATA_SNAPSHOTS_DIR / "train.csv", train_rows)
    _write_csv(DATA_SNAPSHOTS_DIR / "val.csv", val_rows)
    _write_csv(DATA_SNAPSHOTS_DIR / "test.csv", test_rows)
    _write_csv(DATA_SNAPSHOTS_DIR / "score.csv", score_rows)

    # Collinearity audit on scoring snapshot (avoids SHAP distortion like IBM Telco TotalCharges!)
    collinear_pairs = []
    numeric_check = [
        "recency_days", "frequency_all", "monetary_net_total", "gross_margin_total",
        "tenure_days", "completed_renewals", "promo_order_share", "avg_discount_pct",
    ]
    cols_vec = {c: [float(r[c]) for r in score_rows] for c in numeric_check}
    for i in range(len(numeric_check)):
        for j in range(i + 1, len(numeric_check)):
            a, b = numeric_check[i], numeric_check[j]
            corr = _pearson(cols_vec[a], cols_vec[b])
            if abs(corr) >= 0.90:
                collinear_pairs.append({"col_a": a, "col_b": b, "pearson_r": round(corr, 4)})

    meta = {
        "counts": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows), "score": len(score_rows)},
        "collinear_pairs_ge_090": collinear_pairs,
        "feature_count": len(FEATURE_COLS),
    }
    with open(REPORTS_DIR / "feature_audit.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


if __name__ == "__main__":
    info = build_all_snapshots()
    print("Feature build complete:", json.dumps(info, indent=2))
