"""Schema validation (Pydantic v2), SQLite warehouse load, and 7 plausibility checks.

Acts as the automated data-quality gate before feature engineering or modeling.
If any critical invariant fails (negative prices, duplicate IDs, future dates,
order before signup, cancel before start), the pipeline stops loudly.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, REPORTS_DIR, ensure_dirs, load_config

DB_PATH = DATA_PROCESSED_DIR / "predictiq.db"


class CustomerSchema(BaseModel):
    customer_id: str = Field(min_length=2)
    signup_date: dt.date
    acquisition_channel: Literal["paid_social", "organic", "referral", "email"]
    region: str
    age_band: str
    marketing_opt_in: Literal[0, 1]


class SubscriptionSchema(BaseModel):
    subscription_id: str
    customer_id: str
    plan_name: str
    billing_cadence_days: Literal[30, 45, 60]
    plan_price: float = Field(gt=0)
    start_date: dt.date
    status: Literal["active", "paused", "cancelled"]
    next_billing_date: dt.date
    cancel_date: dt.date | None = None
    cancel_reason: str = ""
    paused_cycles: int = Field(ge=0)
    auto_renew: Literal[0, 1]

    @model_validator(mode="after")
    def check_dates(self) -> "SubscriptionSchema":
        if self.cancel_date is not None and self.cancel_date < self.start_date:
            raise ValueError(f"cancel_date {self.cancel_date} < start_date {self.start_date}")
        return self


class TransactionSchema(BaseModel):
    order_id: str
    customer_id: str
    order_date: dt.date
    order_type: Literal["subscription_renewal", "add_on", "one_off"]
    gross_amount: float = Field(ge=0)
    discount_amount: float = Field(ge=0)
    promo_flag: Literal[0, 1]
    net_revenue: float = Field(ge=0)
    cogs: float = Field(ge=0)
    payment_status: Literal["paid", "failed", "refunded"]

    @model_validator(mode="after")
    def check_amounts(self) -> "TransactionSchema":
        if self.discount_amount > self.gross_amount + 0.01:
            raise ValueError(f"discount {self.discount_amount} > gross {self.gross_amount}")
        if self.payment_status == "paid" and self.net_revenue < 0:
            raise ValueError("paid order cannot have negative net_revenue")
        return self


def _init_sqlite(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        DROP TABLE IF EXISTS events;
        DROP TABLE IF EXISTS order_items;
        DROP TABLE IF EXISTS transactions;
        DROP TABLE IF EXISTS subscriptions;
        DROP TABLE IF EXISTS customers;

        CREATE TABLE customers (
            customer_id TEXT PRIMARY KEY,
            signup_date TEXT NOT NULL,
            acquisition_channel TEXT NOT NULL,
            region TEXT NOT NULL,
            age_band TEXT NOT NULL,
            marketing_opt_in INTEGER NOT NULL,
            true_archetype TEXT
        );

        CREATE TABLE subscriptions (
            subscription_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            plan_name TEXT NOT NULL,
            billing_cadence_days INTEGER NOT NULL,
            plan_price REAL NOT NULL,
            start_date TEXT NOT NULL,
            status TEXT NOT NULL,
            next_billing_date TEXT NOT NULL,
            cancel_date TEXT,
            cancel_reason TEXT,
            paused_cycles INTEGER NOT NULL,
            auto_renew INTEGER NOT NULL
        );

        CREATE TABLE transactions (
            order_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            order_date TEXT NOT NULL,
            order_type TEXT NOT NULL,
            gross_amount REAL NOT NULL,
            discount_amount REAL NOT NULL,
            discount_code TEXT,
            promo_flag INTEGER NOT NULL,
            net_revenue REAL NOT NULL,
            cogs REAL NOT NULL,
            payment_status TEXT NOT NULL
        );

        CREATE TABLE order_items (
            order_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            category TEXT NOT NULL,
            sku_name TEXT NOT NULL,
            qty INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            expected_usage_days INTEGER NOT NULL
        );

        CREATE TABLE events (
            event_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            event_date TEXT NOT NULL,
            event_type TEXT NOT NULL
        );

        CREATE INDEX idx_txns_cust_date ON transactions(customer_id, order_date);
        CREATE INDEX idx_txns_date ON transactions(order_date);
        CREATE INDEX idx_items_order ON order_items(order_id);
        CREATE INDEX idx_subs_cust ON subscriptions(customer_id);
        CREATE INDEX idx_events_cust_date ON events(customer_id, event_date);
    """)


def validate_and_load(
    raw_dir: Path = DATA_RAW_DIR,
    db_path: Path = DB_PATH,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate raw CSVs with Pydantic v2, load into SQLite, and emit 7 plausibility checks."""
    ensure_dirs()
    cfg = cfg or load_config()
    end_date = dt.date.fromisoformat(cfg["project"]["end_date"])
    promo_windows = [
        (dt.date.fromisoformat(p["start"]), dt.date.fromisoformat(p["end"]))
        for p in cfg["simulation"]["promo_windows"]
    ]

    def is_promo_day(d: dt.date) -> bool:
        return any(s <= d <= e for s, e in promo_windows)

    errors: list[str] = []
    signup_map: dict[str, dt.date] = {}

    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    _init_sqlite(conn)

    # 1. Customers
    cust_batch = []
    seen_cids: set[str] = set()
    with open(raw_dir / "customers.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            obj = CustomerSchema(
                customer_id=row["customer_id"],
                signup_date=dt.date.fromisoformat(row["signup_date"]),
                acquisition_channel=row["acquisition_channel"],
                region=row["region"],
                age_band=row["age_band"],
                marketing_opt_in=int(row["marketing_opt_in"]),
            )
            if obj.customer_id in seen_cids:
                errors.append(f"Duplicate customer_id: {obj.customer_id}")
            if obj.signup_date > end_date:
                errors.append(f"Future signup_date: {obj.customer_id} {obj.signup_date}")
            seen_cids.add(obj.customer_id)
            signup_map[obj.customer_id] = obj.signup_date
            cust_batch.append((
                obj.customer_id, obj.signup_date.isoformat(), obj.acquisition_channel,
                obj.region, obj.age_band, obj.marketing_opt_in, row.get("true_archetype", ""),
            ))
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?)", cust_batch)

    # 2. Subscriptions
    sub_batch = []
    seen_sids: set[str] = set()
    with open(raw_dir / "subscriptions.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            c_dt = dt.date.fromisoformat(row["cancel_date"]) if row["cancel_date"] else None
            obj = SubscriptionSchema(
                subscription_id=row["subscription_id"],
                customer_id=row["customer_id"],
                plan_name=row["plan_name"],
                billing_cadence_days=int(row["billing_cadence_days"]),
                plan_price=float(row["plan_price"]),
                start_date=dt.date.fromisoformat(row["start_date"]),
                status=row["status"],
                next_billing_date=dt.date.fromisoformat(row["next_billing_date"]),
                cancel_date=c_dt,
                cancel_reason=row.get("cancel_reason", ""),
                paused_cycles=int(row["paused_cycles"]),
                auto_renew=int(row["auto_renew"]),
            )
            if obj.subscription_id in seen_sids:
                errors.append(f"Duplicate subscription_id: {obj.subscription_id}")
            if obj.customer_id not in signup_map:
                errors.append(f"Orphan subscription customer: {obj.customer_id}")
            if obj.cancel_date and obj.cancel_date > end_date:
                errors.append(f"Future cancel_date: {obj.subscription_id}")
            seen_sids.add(obj.subscription_id)
            sub_batch.append((
                obj.subscription_id, obj.customer_id, obj.plan_name, obj.billing_cadence_days,
                obj.plan_price, obj.start_date.isoformat(), obj.status,
                obj.next_billing_date.isoformat(),
                obj.cancel_date.isoformat() if obj.cancel_date else None,
                obj.cancel_reason, obj.paused_cycles, obj.auto_renew,
            ))
    conn.executemany("INSERT INTO subscriptions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", sub_batch)

    # 3. Transactions (sample full check on all rows)
    txn_batch = []
    seen_oids: set[str] = set()
    rev_by_cust: dict[str, float] = defaultdict(float)
    orders_by_cust: dict[str, int] = Counter()
    promo_day_orders = 0
    non_promo_day_orders = 0
    promo_margin_sum = 0.0
    promo_rev_sum = 0.0
    regular_margin_sum = 0.0
    regular_rev_sum = 0.0

    with open(raw_dir / "transactions.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            obj = TransactionSchema(
                order_id=row["order_id"],
                customer_id=row["customer_id"],
                order_date=dt.date.fromisoformat(row["order_date"]),
                order_type=row["order_type"],
                gross_amount=float(row["gross_amount"]),
                discount_amount=float(row["discount_amount"]),
                promo_flag=int(row["promo_flag"]),
                net_revenue=float(row["net_revenue"]),
                cogs=float(row["cogs"]),
                payment_status=row["payment_status"],
            )
            if obj.order_id in seen_oids:
                errors.append(f"Duplicate order_id: {obj.order_id}")
            if obj.order_date < signup_map.get(obj.customer_id, dt.date.max):
                errors.append(f"Order before signup: {obj.order_id}")
            if obj.order_date > end_date:
                errors.append(f"Future order_date: {obj.order_id}")
            seen_oids.add(obj.order_id)

            if obj.payment_status == "paid":
                rev_by_cust[obj.customer_id] += obj.net_revenue
                orders_by_cust[obj.customer_id] += 1
                if is_promo_day(obj.order_date):
                    promo_day_orders += 1
                    promo_rev_sum += obj.net_revenue
                    promo_margin_sum += (obj.net_revenue - obj.cogs)
                else:
                    non_promo_day_orders += 1
                    regular_rev_sum += obj.net_revenue
                    regular_margin_sum += (obj.net_revenue - obj.cogs)

            txn_batch.append((
                obj.order_id, obj.customer_id, obj.order_date.isoformat(), obj.order_type,
                obj.gross_amount, obj.discount_amount, row.get("discount_code", ""),
                obj.promo_flag, obj.net_revenue, obj.cogs, obj.payment_status,
            ))
    conn.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?)", txn_batch)

    # 4. Order items
    item_batch = []
    with open(raw_dir / "order_items.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            item_batch.append((
                row["order_id"], row["product_id"], row["category"], row["sku_name"],
                int(row["qty"]), float(row["unit_price"]), int(row["expected_usage_days"]),
            ))
    conn.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?,?)", item_batch)

    # 5. Events
    ev_batch = []
    with open(raw_dir / "events.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ev_batch.append((row["event_id"], row["customer_id"], row["event_date"], row["event_type"]))
    conn.executemany("INSERT INTO events VALUES (?,?,?,?)", ev_batch)
    conn.commit()

    if errors:
        raise ValueError(f"Data validation FAILED with {len(errors)} errors. First 5: {errors[:5]}")

    # --- 7 Plausibility Checks ---
    # 1. Revenue concentration (Pareto check)
    revs_sorted = sorted(rev_by_cust.values(), reverse=True)
    top_20_n = max(1, int(len(revs_sorted) * 0.20))
    total_rev = sum(revs_sorted)
    top_20_share = sum(revs_sorted[:top_20_n]) / total_rev if total_rev else 0.0
    one_order_share = sum(1 for c in orders_by_cust.values() if c == 1) / len(cust_batch)

    # 2. Skincare replenishment cycle check (median & IQR for manual skincare orders)
    skincare_gaps = [
        r[0] for r in conn.execute("""
            WITH sc AS (
                SELECT DISTINCT t.customer_id, t.order_date,
                    LAG(t.order_date) OVER (PARTITION BY t.customer_id ORDER BY t.order_date) AS prev_dt
                FROM transactions t
                JOIN order_items oi ON t.order_id = oi.order_id
                JOIN customers c ON t.customer_id = c.customer_id
                WHERE t.payment_status = 'paid'
                  AND oi.category = 'skincare_serum'
                  AND t.order_type IN ('one_off', 'add_on')
                  AND c.true_archetype = 'skincare_replenish'
            )
            SELECT CAST(julianday(order_date) - julianday(prev_dt) AS INTEGER) AS gap
            FROM sc WHERE prev_dt IS NOT NULL
        """).fetchall()
        if r[0] is not None and 7 <= r[0] <= 120
    ]
    skincare_median = statistics.median(skincare_gaps) if skincare_gaps else 0.0
    skincare_gaps_sorted = sorted(skincare_gaps)
    sk_p25 = skincare_gaps_sorted[int(0.25 * len(skincare_gaps_sorted))] if skincare_gaps_sorted else 0
    sk_p75 = skincare_gaps_sorted[int(0.75 * len(skincare_gaps_sorted))] if skincare_gaps_sorted else 0

    # 3. Promo day spike & margin dip
    total_promo_days = sum((e - s).days + 1 for s, e in promo_windows)
    total_window_days = (end_date - dt.date.fromisoformat(cfg["project"]["start_date"])).days + 1
    non_promo_days = max(1, total_window_days - total_promo_days)
    promo_daily_rate = promo_day_orders / max(1, total_promo_days)
    regular_daily_rate = non_promo_day_orders / non_promo_days
    promo_spike_mult = promo_daily_rate / max(1e-6, regular_daily_rate)
    promo_margin_pct = promo_margin_sum / max(1e-6, promo_rev_sum)
    regular_margin_pct = regular_margin_sum / max(1e-6, regular_rev_sum)

    # 4. Subscription cohort retention curve (months 1, 2, 3, 6, 9, 12)
    cohort_retention = {}
    for m in (1, 2, 3, 6, 9, 12):
        eligible, retained = conn.execute("""
            SELECT
                COUNT(*),
                SUM(CASE WHEN cancel_date IS NULL OR (julianday(cancel_date) - julianday(start_date)) > ? * 30.0 THEN 1 ELSE 0 END)
            FROM subscriptions
            WHERE (julianday(?) - julianday(start_date)) >= ? * 30.0
        """, (m, cfg["project"]["end_date"], m)).fetchone()
        cohort_retention[f"m{m}"] = round((retained or 0) / eligible, 4) if eligible else None

    # 5. Early cancellation clustering
    sub_total, sub_cancelled, early_cancel = conn.execute("""
        SELECT
            COUNT(*),
            SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END),
            SUM(CASE WHEN status = 'cancelled' AND (julianday(cancel_date) - julianday(start_date)) <= 90 THEN 1 ELSE 0 END)
        FROM subscriptions
    """).fetchone()

    # 6. Cancel reasons breakdown
    cancel_reasons = dict(conn.execute("""
        SELECT cancel_reason, COUNT(*)
        FROM subscriptions
        WHERE status = 'cancelled'
        GROUP BY cancel_reason
        ORDER BY COUNT(*) DESC
    """).fetchall())

    # 7. Payment failure rate
    total_renewals, failed_renewals = conn.execute("""
        SELECT COUNT(*), SUM(CASE WHEN payment_status = 'failed' THEN 1 ELSE 0 END)
        FROM transactions WHERE order_type = 'subscription_renewal'
    """).fetchone()

    # 8. Monthly order volume series (for dashboard visual)
    monthly_orders = [
        {"month": r[0], "orders": r[1], "revenue": round(r[2], 2), "margin": round(r[3], 2)}
        for r in conn.execute("""
            SELECT strftime('%Y-%m', order_date) AS ym,
                   COUNT(*), SUM(net_revenue), SUM(net_revenue - cogs)
            FROM transactions WHERE payment_status = 'paid'
            GROUP BY ym ORDER BY ym
        """).fetchall()
    ]

    conn.close()

    report = {
        "validation_passed": True,
        "error_count": 0,
        "row_counts": {
            "customers": len(cust_batch),
            "subscriptions": len(sub_batch),
            "transactions": len(txn_batch),
            "order_items": len(item_batch),
            "events": len(ev_batch),
        },
        "plausibility_checks": {
            "top_20pct_revenue_share": round(top_20_share, 4),
            "one_order_customer_share": round(one_order_share, 4),
            "skincare_replenish_median_days": round(float(skincare_median), 1),
            "skincare_replenish_iqr_days": [sk_p25, sk_p75],
            "promo_order_spike_multiplier": round(promo_spike_mult, 2),
            "promo_margin_pct": round(promo_margin_pct, 4),
            "regular_margin_pct": round(regular_margin_pct, 4),
            "overall_sub_cancel_rate": round(sub_cancelled / max(1, sub_total), 4),
            "early_90d_share_of_cancels": round((early_cancel or 0) / max(1, sub_cancelled), 4),
            "renewal_payment_fail_rate": round((failed_renewals or 0) / max(1, total_renewals), 4),
            "cohort_retention_curve": cohort_retention,
            "cancel_reasons": cancel_reasons,
            "total_paid_net_revenue": round(total_rev, 2),
        },
        "monthly_orders": monthly_orders,
    }

    with open(REPORTS_DIR / "plausibility_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    r = validate_and_load()
    print(json.dumps(r["plausibility_checks"], indent=2))
