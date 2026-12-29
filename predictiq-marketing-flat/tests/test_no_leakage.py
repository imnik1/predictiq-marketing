"""Automated sanity, leakage, and concrete-case tests (stdlib unittest — zero deps).

Run with:
  python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import unittest
from pathlib import Path

from src.config import DATA_PROCESSED_DIR, DATA_SNAPSHOTS_DIR, REPORTS_DIR, load_config
from src.recommend import decide_action


class TestPredictIQIntegrity(unittest.TestCase):
    def test_no_future_leakage_in_snapshots(self) -> None:
        """Every snapshot row's max_feature_date must be <= snapshot_date (strict T0 wall)."""
        for name in ("train.csv", "val.csv", "test.csv", "score.csv"):
            p = DATA_SNAPSHOTS_DIR / name
            self.assertTrue(p.exists(), f"Missing snapshot {p}")
            with open(p, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.assertLessEqual(
                        row["max_feature_date"],
                        row["snapshot_date"],
                        f"LEAKAGE in {name}: {row['customer_id']} has feature date "
                        f"{row['max_feature_date']} > snapshot {row['snapshot_date']}",
                    )

    def test_no_hidden_archetype_or_cancel_reason_in_features(self) -> None:
        """Simulator ground-truth labels and post-churn reasons must never enter snapshots."""
        forbidden = {"true_archetype", "cancel_reason"}
        for name in ("train.csv", "val.csv", "test.csv", "score.csv"):
            with open(DATA_SNAPSHOTS_DIR / name, newline="", encoding="utf-8") as f:
                headers = set(csv.DictReader(f).fieldnames or [])
                self.assertEqual(headers & forbidden, set(), f"Forbidden cols leaked into {name}")

    def test_no_duplicate_customers_in_action_queue(self) -> None:
        with open(REPORTS_DIR / "action_queue.csv", newline="", encoding="utf-8") as f:
            cids = [r["customer_id"] for r in csv.DictReader(f)]
        self.assertEqual(len(cids), len(set(cids)), "Duplicate customer_id in action_queue.csv")
        self.assertGreaterEqual(len(cids), 9500)

    def test_case1_45d_skincare_replenishment_timing(self) -> None:
        """Day 38 of a 45-day cycle (4d ship + 4d buffer => trigger Day 37) must fire P3 reminder."""
        rules = dict(load_config()["business_rules"])
        rules["holdout_control_pct"] = 0.0  # disable holdout for deterministic rule check
        row = {
            "customer_id": "TEST_CASE1",
            "marketing_opt_in": 1,
            "recency_days": 38,
            "is_active_subscriber": 0,
            "cancelled_before_t0": 0,
            "billing_cadence_days": 0,
            "failed_payment_count_90d": 0,
            "ever_paused_flag": 0,
            "support_tickets_30d": 0,
            "churn_prob_60d": 0.20,
            "repeat_prob_60d": 0.65,
            "total_clv_12m": 180.0,
            "p_alive_nonsub": 0.85,
            "promo_order_share": 0.10,
            "skincare_orders": 4,
            "skincare_recency_days": 38,
            "predicted_cycle_days": 45.0,
            "last_product_id": "P001",
            "last_sku_name": "Vitamin C Brightening Serum 50ml",
            "next_top_category": "skincare_serum",
        }
        dec = decide_action(row, clv_p60=200.0, clv_p80=350.0, affinity={}, rules=rules)
        self.assertEqual(dec["priority"], "P3_SKINCARE_REPLENISHMENT")
        self.assertIn("0% discount", dec["offer"])

    def test_case2_90d_silent_distinguishes_sub_vs_cancelled(self) -> None:
        """Active 90d plan silent 91d is NOT churned; cancelled/lapsed high-CLV IS routed to win-back."""
        rules = dict(load_config()["business_rules"])
        rules["holdout_control_pct"] = 0.0
        base = {
            "customer_id": "TEST_CASE2",
            "marketing_opt_in": 1,
            "recency_days": 92,
            "failed_payment_count_90d": 0,
            "ever_paused_flag": 0,
            "support_tickets_30d": 0,
            "churn_prob_60d": 0.20,
            "repeat_prob_60d": 0.15,
            "total_clv_12m": 320.0,
            "p_alive_nonsub": 0.42,
            "promo_order_share": 0.20,
            "skincare_orders": 0,
            "skincare_recency_days": 999,
            "predicted_cycle_days": 45.0,
            "last_product_id": "P007",
            "next_top_category": "gift_set",
        }
        # Sub-case A: active 90d subscriber -> suppressed (normal!)
        active_90 = {**base, "is_active_subscriber": 1, "cancelled_before_t0": 0, "billing_cadence_days": 90}
        dec_a = decide_action(active_90, clv_p60=200.0, clv_p80=350.0, affinity={}, rules=rules)
        self.assertEqual(dec_a["priority"], "P0_SUPPRESSED_NORMAL_CYCLE")

        # Sub-case B: cancelled / lapsed high-CLV -> P4 win-back
        lapsed = {**base, "is_active_subscriber": 0, "cancelled_before_t0": 1, "billing_cadence_days": 0}
        dec_b = decide_action(lapsed, clv_p60=200.0, clv_p80=350.0, affinity={}, rules=rules)
        self.assertEqual(dec_b["priority"], "P4_WINBACK_90D_HIGH_CLV")

    def test_involuntary_churn_never_discounted(self) -> None:
        rules = dict(load_config()["business_rules"])
        row = {
            "customer_id": "TEST_PAYFAIL",
            "marketing_opt_in": 1,
            "recency_days": 31,
            "is_active_subscriber": 1,
            "cancelled_before_t0": 0,
            "billing_cadence_days": 30,
            "failed_payment_count_90d": 1,
            "ever_paused_flag": 0,
            "support_tickets_30d": 0,
            "churn_prob_60d": 0.72,
            "repeat_prob_60d": 0.10,
            "total_clv_12m": 300.0,
            "p_alive_nonsub": 0.50,
            "promo_order_share": 0.20,
            "skincare_orders": 0,
            "skincare_recency_days": 999,
            "predicted_cycle_days": 45.0,
        }
        dec = decide_action(row, clv_p60=200.0, clv_p80=350.0, affinity={}, rules=rules)
        self.assertEqual(dec["priority"], "P1_PAYMENT_RECOVERY")
        self.assertIn("0% discount", dec["offer"])


if __name__ == "__main__":
    unittest.main()
