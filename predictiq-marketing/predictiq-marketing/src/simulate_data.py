"""Realistic 10,000-customer hybrid subscription data simulator (PredictIQ Marketing).

Generates 5 relational tables over 24 months (2025-01-01 to 2026-12-31):
  - customers.csv       (demographics, channel, opt-in; plus hidden true_archetype for validation only)
  - subscriptions.csv   (plan, cadence 30/45/60d, status, cancel_date, cancel_reason, paused_cycles)
  - transactions.csv    (renewals, add-ons, one-off orders, discounts, COGS, payment_status)
  - order_items.csv     (SKU, category, qty, unit_price, expected_usage_days)
  - events.csv          (emails, site visits, cart abandons, support tickets, pause clicks)

Uses ONLY Python 3.12 stdlib so it runs cleanly with zero external dependencies.
"""
from __future__ import annotations

import csv
import datetime as dt
import math
import random
from pathlib import Path
from typing import Any

from src.config import DATA_RAW_DIR, ensure_dirs, load_config

PRODUCTS = [
    # (product_id, sku_name, category, unit_price, cogs, expected_usage_days)
    ("P001", "Vitamin C Brightening Serum 50ml", "skincare_serum", 54.00, 19.40, 45),
    ("P002", "Hyaluronic Hydration Serum 50ml", "skincare_serum", 48.00, 16.80, 45),
    ("P003", "Gentle Amino Acid Cleanser 150ml", "skincare_cleanser", 28.00, 9.80, 45),
    ("P004", "Ceramide Barrier Moisturizer 75ml", "moisturizer", 42.00, 15.10, 45),
    ("P005", "Daily Mineral SPF 40 Fluid", "moisturizer", 34.00, 12.20, 45),
    ("P006", "Collagen Glow Supplement (30d)", "supplement", 38.00, 13.70, 30),
    ("P007", "Evening Renewal Ritual Gift Set", "gift_set", 86.00, 32.00, 90),
    ("P008", "Travel Recovery Mini Kit", "gift_set", 32.00, 12.80, 30),
]

SUB_PLANS = {
    30: ("Core Monthly Routine", 45.00, 16.20, "P003"),
    45: ("Skincare 45-Day Replenish", 54.00, 19.40, "P001"),
    60: ("Bi-Monthly Wellness Box", 78.00, 28.50, "P004"),
}

CHANNELS = ["paid_social", "organic", "referral", "email"]
CHANNEL_WEIGHTS = [0.40, 0.30, 0.15, 0.15]
REGIONS = ["North", "South", "East", "West", "Metro"]
AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55+"]
AGE_WEIGHTS = [0.16, 0.36, 0.26, 0.14, 0.08]


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _parse_date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def _seasonal_multiplier(d: dt.date) -> float:
    if d.month in (11, 12):
        return 1.32
    if d.month in (1, 2):
        return 0.86
    if d.month in (6, 7):
        return 1.08
    return 1.0


def _weighted_choice(rng: random.Random, items: list[Any], weights: list[float]) -> Any:
    return rng.choices(items, weights=weights, k=1)[0]


def simulate_dataset(output_dir: Path = DATA_RAW_DIR, cfg: dict[str, Any] | None = None) -> dict[str, int]:
    """Generate the 5 relational CSV tables and return row counts."""
    ensure_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg or load_config()

    seed = int(cfg["project"]["seed"])
    n_customers = int(cfg["project"]["n_customers"])
    start_date = _parse_date(cfg["project"]["start_date"])
    end_date = _parse_date(cfg["project"]["end_date"])
    total_days = (end_date - start_date).days

    sim_cfg = cfg["simulation"]
    arch_names = list(sim_cfg["archetype_weights"].keys())
    arch_weights = list(sim_cfg["archetype_weights"].values())
    soft_decline_rate = float(sim_cfg["soft_payment_decline_rate"])

    promo_windows = [
        (_parse_date(p["start"]), _parse_date(p["end"]), float(p["discount_pct"]), p["name"])
        for p in sim_cfg["promo_windows"]
    ]

    def promo_on(d: dt.date) -> tuple[float, str]:
        for s, e, pct, name in promo_windows:
            if s <= d <= e:
                code = name.upper().replace(" ", "_").replace("%", "PCT")
                return pct, code
        return 0.0, ""

    rng = random.Random(seed)

    customers_rows: list[list[Any]] = []
    subs_rows: list[list[Any]] = []
    txns_rows: list[list[Any]] = []
    items_rows: list[list[Any]] = []
    events_rows: list[list[Any]] = []

    order_seq = 0
    sub_seq = 0
    event_seq = 0

    for idx in range(1, n_customers + 1):
        cid = f"C{idx:05d}"
        arch = _weighted_choice(rng, arch_names, arch_weights)

        # Staggered signup dates across first 580 days so cohorts mature naturally
        # Reserve ~450 customers who joined early enough to cleanly demonstrate 45d/90d cycles
        signup_offset = rng.randint(0, min(580, total_days - 120))
        signup_date = start_date + dt.timedelta(days=signup_offset)
        channel = _weighted_choice(rng, CHANNELS, CHANNEL_WEIGHTS)
        region = rng.choice(REGIONS)
        age_band = _weighted_choice(rng, AGE_BANDS, AGE_WEIGHTS)
        opt_in = 0 if rng.random() < 0.08 else 1

        customers_rows.append([cid, signup_date.isoformat(), channel, region, age_band, opt_in, arch])

        # Overlapping continuous latent traits (avoid trivial deterministic splits!)
        if arch == "loyal_sub":
            disc_sens = rng.uniform(0.05, 0.45)
            has_sub = rng.random() < 0.88
            base_open = rng.uniform(0.28, 0.58)
            base_visit = rng.uniform(0.9, 2.4)
        elif arch == "skincare_replenish":
            disc_sens = rng.uniform(0.10, 0.52)
            has_sub = rng.random() < 0.45
            base_open = rng.uniform(0.25, 0.52)
            base_visit = rng.uniform(0.8, 2.0)
        elif arch == "discount_hunter":
            disc_sens = rng.uniform(0.68, 0.99)
            has_sub = rng.random() < 0.22
            base_open = rng.uniform(0.18, 0.45)
            base_visit = rng.uniform(0.6, 1.8)
        elif arch == "one_time":
            disc_sens = rng.uniform(0.25, 0.80)
            has_sub = rng.random() < 0.30
            base_open = rng.uniform(0.08, 0.28)
            base_visit = rng.uniform(0.2, 0.7)
        else:  # at_risk
            disc_sens = rng.uniform(0.20, 0.72)
            has_sub = rng.random() < 0.78
            base_open = rng.uniform(0.22, 0.48)
            base_visit = rng.uniform(0.7, 1.9)

        # Silent-loyalist noise: 12% of loyalists rarely open emails despite paying!
        if arch == "loyal_sub" and rng.random() < 0.12:
            base_open = rng.uniform(0.02, 0.10)

        cancel_date: dt.date | None = None
        cadence_days: int | None = None
        paused_cycles = 0

        if has_sub:
            sub_seq += 1
            sub_id = f"S{sub_seq:05d}"
            if arch == "skincare_replenish":
                cadence_days = 45 if rng.random() < 0.80 else 60
            elif arch == "loyal_sub":
                cadence_days = _weighted_choice(rng, [30, 45, 60], [0.60, 0.22, 0.18])
            else:
                cadence_days = _weighted_choice(rng, [30, 45, 60], [0.68, 0.17, 0.15])

            plan_name, plan_price, plan_cogs, plan_pid = SUB_PLANS[cadence_days]
            plan_prod = next(p for p in PRODUCTS if p[0] == plan_pid)

            cur_date = signup_date
            cycle_num = 0
            status = "active"
            cancel_reason = ""
            auto_renew = 1
            next_billing = signup_date
            ever_failed_recent = 0

            while cur_date <= end_date:
                cycle_num += 1
                promo_pct, promo_code = promo_on(cur_date)
                # Intro discount applies on cycle 1 if promo or paid_social acquisition
                disc_pct = 0.0
                disc_code = ""
                if cycle_num == 1:
                    if promo_pct > 0:
                        disc_pct, disc_code = promo_pct, promo_code
                    elif channel == "paid_social" and rng.random() < 0.50:
                        disc_pct, disc_code = 0.15, "WELCOME15"
                elif disc_sens > 0.78 and rng.random() < 0.15:
                    disc_pct, disc_code = 0.10, "LOYALTY10"

                # Simulate pause before billing (15% chance for hesitant users)
                if cycle_num >= 2 and status == "active":
                    p_pause = 0.02 + (0.06 if arch == "at_risk" else 0.0) + (0.03 if arch == "discount_hunter" else 0.0)
                    if rng.random() < p_pause:
                        paused_cycles += 1
                        event_seq += 1
                        events_rows.append([
                            f"E{event_seq:07d}", cid,
                            (cur_date - dt.timedelta(days=rng.randint(1, 5))).isoformat(),
                            "pause_click",
                        ])
                        if paused_cycles == 1:
                            # Skip one cycle instead of cancelling immediately
                            cur_date += dt.timedelta(days=cadence_days)
                            next_billing = cur_date
                            if cur_date > end_date:
                                status = "paused"
                            continue

                payment_failed = (cycle_num > 1) and (rng.random() < soft_decline_rate + (0.02 if arch == "at_risk" else 0.0))
                order_seq += 1
                oid = f"O{order_seq:06d}"
                disc_amt = round(plan_price * disc_pct, 2)
                net_rev = 0.0 if payment_failed else round(plan_price - disc_amt, 2)
                cogs_val = 0.0 if payment_failed else plan_cogs
                pay_status = "failed" if payment_failed else "paid"
                # 1.5% rare refunds on paid orders
                if not payment_failed and rng.random() < 0.015:
                    pay_status = "refunded"

                txns_rows.append([
                    oid, cid, cur_date.isoformat(), "subscription_renewal",
                    plan_price, disc_amt, disc_code, 1 if disc_amt > 0 else 0,
                    net_rev, cogs_val, pay_status,
                ])
                items_rows.append([oid, plan_prod[0], plan_prod[2], plan_prod[1], 1, plan_prod[3], plan_prod[5]])

                # Friction signal leading up to cancellation
                support_ticket_this_cycle = rng.random() < (
                    0.22 if arch == "at_risk" else (0.14 if payment_failed else 0.04)
                )
                if support_ticket_this_cycle:
                    event_seq += 1
                    t_date = min(end_date, cur_date + dt.timedelta(days=rng.randint(1, max(2, cadence_days // 3))))
                    events_rows.append([f"E{event_seq:07d}", cid, t_date.isoformat(), "support_ticket"])

                # Effective cancellation logit (realistic noise prevents fake 99% AUC!)
                logit_cancel = (
                    -2.55
                    + (0.75 if cycle_num == 1 else 0.0)
                    - 0.075 * min(cycle_num, 14)
                    + (1.45 if arch == "at_risk" else 0.0)
                    + (1.85 if arch == "one_time" else 0.0)
                    + (0.95 if arch == "discount_hunter" else 0.0)
                    + (-0.65 if arch == "loyal_sub" else 0.0)
                    + (-0.35 if arch == "skincare_replenish" else 0.0)
                    + (1.55 if payment_failed else 0.0)
                    + (0.85 if support_ticket_this_cycle else 0.0)
                    + (0.55 if cycle_num == 2 and disc_pct == 0 and disc_sens > 0.7 else 0.0)
                    + (0.25 if cadence_days == 30 else (-0.15 if cadence_days == 60 else 0.0))
                    + rng.gauss(0.0, 0.55)  # unmodeled real-world shocks
                )

                # Adjust logit to match realistic cycle length (per-cycle probability)
                if rng.random() < _sigmoid(logit_cancel):
                    c_offset = rng.randint(2, max(3, cadence_days - 2))
                    potential_cancel = cur_date + dt.timedelta(days=c_offset)
                    if potential_cancel <= end_date:
                        status = "cancelled"
                        cancel_date = potential_cancel
                        auto_renew = 0
                        next_billing = potential_cancel
                        if payment_failed:
                            cancel_reason = "payment_failed"
                        elif support_ticket_this_cycle and rng.random() < 0.55:
                            cancel_reason = "product_issue"
                        elif arch == "discount_hunter":
                            cancel_reason = "price"
                        elif rng.random() < 0.25:
                            cancel_reason = "too_much_product"
                        elif rng.random() < 0.15:
                            cancel_reason = "unknown_noise"
                        else:
                            cancel_reason = "switching_brand"
                        break

                ever_failed_recent = 1 if payment_failed else 0
                cur_date += dt.timedelta(days=cadence_days)
                next_billing = cur_date

            subs_rows.append([
                sub_id, cid, plan_name, cadence_days, plan_price,
                signup_date.isoformat(), status, next_billing.isoformat(),
                cancel_date.isoformat() if cancel_date else "",
                cancel_reason, paused_cycles, auto_renew,
            ])

        # Non-subscription orders: one-off initial purchase + replenish cycles + promo spikes
        if not has_sub:
            order_seq += 1
            oid = f"O{order_seq:06d}"
            promo_pct, promo_code = promo_on(signup_date)
            disc_pct = promo_pct if promo_pct > 0 else (0.15 if disc_sens > 0.65 and rng.random() < 0.7 else 0.0)
            disc_code = promo_code if promo_pct > 0 else ("WELCOME15" if disc_pct > 0 else "")

            # Initial product selection
            if arch == "skincare_replenish":
                prod = _weighted_choice(rng, [PRODUCTS[0], PRODUCTS[1], PRODUCTS[3]], [0.50, 0.30, 0.20])
            elif arch == "discount_hunter":
                prod = _weighted_choice(rng, [PRODUCTS[6], PRODUCTS[0], PRODUCTS[3], PRODUCTS[7]], [0.35, 0.25, 0.25, 0.15])
            else:
                prod = rng.choice(PRODUCTS[:6])

            qty = 2 if (disc_pct >= 0.20 and disc_sens > 0.65 and rng.random() < 0.45) else 1
            gross = round(prod[3] * qty, 2)
            disc_amt = round(gross * disc_pct, 2)
            txns_rows.append([
                oid, cid, signup_date.isoformat(), "one_off",
                gross, disc_amt, disc_code, 1 if disc_amt > 0 else 0,
                round(gross - disc_amt, 2), round(prod[4] * qty, 2), "paid",
            ])
            items_rows.append([oid, prod[0], prod[2], prod[1], qty, prod[3], prod[5]])

            # Frequent co-purchase pairing (cleanser/SPF with serum)
            if prod[0] in ("P001", "P002") and rng.random() < 0.32:
                addon = PRODUCTS[4] if rng.random() < 0.55 else PRODUCTS[2]
                items_rows.append([oid, addon[0], addon[2], addon[1], 1, addon[3], addon[5]])
                # Update transaction amount accurately
                txns_rows[-1][4] = round(txns_rows[-1][4] + addon[3], 2)
                a_disc = round(addon[3] * disc_pct, 2)
                txns_rows[-1][5] = round(txns_rows[-1][5] + a_disc, 2)
                txns_rows[-1][8] = round(txns_rows[-1][4] - txns_rows[-1][5], 2)
                txns_rows[-1][9] = round(txns_rows[-1][9] + addon[4], 2)

        # Subsequent non-subscription / add-on orders
        # Skincare replenishers follow a noisy ~45-day cycle
        personal_cycle = rng.gauss(45.0, 4.5) if arch == "skincare_replenish" else rng.uniform(30.0, 75.0)
        personal_cycle = max(24.0, personal_cycle)
        next_try = signup_date

        # If a customer stops silently (non-contractual latent death)
        latent_alive = True
        max_manual_tries = 18

        for _ in range(max_manual_tries):
            if arch == "skincare_replenish":
                gap = max(20, int(rng.gauss(personal_cycle, 6.5)))
            elif arch == "discount_hunter":
                # Mostly wait for promo windows (long gaps otherwise)
                gap = max(14, int(rng.expovariate(1.0 / 68.0)))
            else:
                gap = max(14, int(rng.expovariate(1.0 / personal_cycle)))

            next_try = next_try + dt.timedelta(days=gap)
            if next_try > end_date or not latent_alive:
                break

            # If discount hunter, snap ~65% of shopping consideration to nearest promo window
            promo_pct, promo_code = promo_on(next_try)
            if arch == "discount_hunter" and promo_pct == 0:
                for ps, pe, pp, pn in promo_windows:
                    if 0 <= (ps - next_try).days <= 25:
                        next_try = ps + dt.timedelta(days=rng.randint(0, (pe - ps).days))
                        promo_pct, promo_code = pp, pn.upper().replace(" ", "_").replace("%", "PCT")
                        break

            if next_try > end_date:
                break

            # Stop buying after subscription cancelled (mostly!)
            if cancel_date and next_try > cancel_date and rng.random() < 0.85:
                latent_alive = False
                break

            seas = _seasonal_multiplier(next_try)
            p_buy = {
                "loyal_sub": 0.36 if has_sub else 0.65,
                "skincare_replenish": 0.80,
                "discount_hunter": 0.10,
                "one_time": 0.08,
                "at_risk": 0.16,
            }[arch] * seas

            if promo_pct > 0:
                p_buy = min(0.96, p_buy * (1.0 + 4.8 * disc_sens))
            elif disc_sens > 0.75:
                p_buy *= 0.28  # Deal hunters strongly avoid full price

            # Natural non-contractual churn probability per cycle
            p_die = {
                "loyal_sub": 0.03,
                "skincare_replenish": 0.06,
                "discount_hunter": 0.10,
                "one_time": 0.62,
                "at_risk": 0.28,
            }[arch]

            if rng.random() < p_buy:
                order_seq += 1
                oid = f"O{order_seq:06d}"
                if arch == "skincare_replenish":
                    prod = _weighted_choice(rng, [PRODUCTS[0], PRODUCTS[1], PRODUCTS[2], PRODUCTS[3], PRODUCTS[4]],
                                            [0.44, 0.18, 0.14, 0.14, 0.10])
                elif arch == "discount_hunter":
                    prod = _weighted_choice(rng, [PRODUCTS[6], PRODUCTS[0], PRODUCTS[3], PRODUCTS[5], PRODUCTS[7]],
                                            [0.28, 0.22, 0.20, 0.15, 0.15])
                else:
                    prod = rng.choice(PRODUCTS)

                disc_pct = promo_pct
                disc_code = promo_code
                # Occasional personal coupon for hesitant shoppers
                if disc_pct == 0 and disc_sens > 0.65 and rng.random() < 0.35:
                    disc_pct, disc_code = 0.15, "SAVE15"

                stockpile = 2 if (disc_pct >= 0.20 and disc_sens > 0.60 and rng.random() < 0.40) else 1
                gross = round(prod[3] * stockpile, 2)
                disc_amt = round(gross * disc_pct, 2)
                cogs_val = round(prod[4] * stockpile, 2)

                # Co-purchase companion item for basket affinity
                basket = [(prod, stockpile)]
                if prod[0] in ("P001", "P002") and rng.random() < 0.36:
                    comp = PRODUCTS[4] if rng.random() < 0.58 else PRODUCTS[2]
                    basket.append((comp, 1))
                    gross = round(gross + comp[3], 2)
                    c_disc = round(comp[3] * disc_pct, 2)
                    disc_amt = round(disc_amt + c_disc, 2)
                    cogs_val = round(cogs_val + comp[4], 2)
                elif prod[0] == "P003" and rng.random() < 0.28:
                    comp = PRODUCTS[3]
                    basket.append((comp, 1))
                    gross = round(gross + comp[3], 2)
                    disc_amt = round(disc_amt + round(comp[3] * disc_pct, 2), 2)
                    cogs_val = round(cogs_val + comp[4], 2)

                otype = "add_on" if (has_sub and (cancel_date is None or next_try <= cancel_date)) else "one_off"
                pay_status = "refunded" if rng.random() < 0.015 else "paid"
                txns_rows.append([
                    oid, cid, next_try.isoformat(), otype,
                    gross, disc_amt, disc_code, 1 if disc_amt > 0 else 0,
                    round(gross - disc_amt, 2), cogs_val, pay_status,
                ])
                for bp, bq in basket:
                    items_rows.append([oid, bp[0], bp[2], bp[1], bq, bp[3], bp[5]])

                # Stockpiling delays next purchase!
                if stockpile == 2:
                    next_try = next_try + dt.timedelta(days=int(personal_cycle * 0.7))

            if rng.random() < p_die:
                latent_alive = False

        # Generate monthly behavioural events (email opens/clicks, web visits, cart abandons)
        # Decay rates gently 30-60 days before voluntary cancellation
        month_cursor = dt.date(signup_date.year, signup_date.month, 1)
        while month_cursor <= end_date:
            m_start = max(month_cursor, signup_date)
            if month_cursor.month == 12:
                next_m = dt.date(month_cursor.year + 1, 1, 1)
            else:
                next_m = dt.date(month_cursor.year, month_cursor.month + 1, 1)
            m_end = min(end_date, next_m - dt.timedelta(days=1))
            if m_start <= m_end:
                decay = 1.0
                if cancel_date:
                    days_to_cancel = (cancel_date - m_start).days
                    if days_to_cancel < 0:
                        decay = 0.08
                    elif days_to_cancel <= 45:
                        decay = 0.42
                    elif days_to_cancel <= 75:
                        decay = 0.68

                # Noisy tracking (missing opens/clicks naturally happen)
                n_emails = 4
                for _ in range(n_emails):
                    if rng.random() < max(0.02, min(0.95, base_open * decay + rng.gauss(0, 0.05))):
                        ev_d = m_start + dt.timedelta(days=rng.randint(0, max(0, (m_end - m_start).days)))
                        event_seq += 1
                        events_rows.append([f"E{event_seq:07d}", cid, ev_d.isoformat(), "email_open"])
                        if rng.random() < 0.28:
                            event_seq += 1
                            events_rows.append([f"E{event_seq:07d}", cid, ev_d.isoformat(), "email_click"])

                n_visits = rng.randint(0, 4) if rng.random() < min(0.95, base_visit * decay / 2.2) else 0
                for _ in range(n_visits):
                    ev_d = m_start + dt.timedelta(days=rng.randint(0, max(0, (m_end - m_start).days)))
                    event_seq += 1
                    events_rows.append([f"E{event_seq:07d}", cid, ev_d.isoformat(), "web_visit"])
                    if rng.random() < 0.20:
                        event_seq += 1
                        events_rows.append([f"E{event_seq:07d}", cid, ev_d.isoformat(), "cart_abandon"])
            month_cursor = next_m

    # Write CSV files
    def _write_csv(filename: str, header: list[str], rows: list[list[Any]]) -> int:
        p = output_dir / filename
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        return len(rows)

    counts = {
        "customers": _write_csv(
            "customers.csv",
            ["customer_id", "signup_date", "acquisition_channel", "region", "age_band", "marketing_opt_in", "true_archetype"],
            customers_rows,
        ),
        "subscriptions": _write_csv(
            "subscriptions.csv",
            ["subscription_id", "customer_id", "plan_name", "billing_cadence_days", "plan_price",
             "start_date", "status", "next_billing_date", "cancel_date", "cancel_reason", "paused_cycles", "auto_renew"],
            subs_rows,
        ),
        "transactions": _write_csv(
            "transactions.csv",
            ["order_id", "customer_id", "order_date", "order_type", "gross_amount",
             "discount_amount", "discount_code", "promo_flag", "net_revenue", "cogs", "payment_status"],
            txns_rows,
        ),
        "order_items": _write_csv(
            "order_items.csv",
            ["order_id", "product_id", "category", "sku_name", "qty", "unit_price", "expected_usage_days"],
            items_rows,
        ),
        "events": _write_csv(
            "events.csv",
            ["event_id", "customer_id", "event_date", "event_type"],
            events_rows,
        ),
    }
    return counts


if __name__ == "__main__":
    res = simulate_dataset()
    print("Simulated PredictIQ Marketing dataset:")
    for k, v in res.items():
        print(f"  {k:15s}: {v:,} rows")
