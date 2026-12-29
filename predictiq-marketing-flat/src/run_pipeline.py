"""One-command automated end-to-end pipeline runner for PredictIQ Marketing.

Usage:
  python3 -m src.run_pipeline                    # Simulate 10k customers + full pipeline
  python3 -m src.run_pipeline --skip-simulate    # Bring your own CSVs in data/raw/ and run!
  python3 -m src.run_pipeline --data-dir path/   # Feed external company CSVs from another folder
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.build_features import build_all_snapshots
from src.config import DATA_RAW_DIR, load_config
from src.models import run_all_models
from src.monitor import run_monitoring
from src.recommend import run_recommendations
from src.simulate_data import simulate_dataset
from src.validate_data import validate_and_load


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PredictIQ Marketing automated pipeline.")
    parser.add_argument("--skip-simulate", action="store_true", help="Use existing CSVs in data/raw/")
    parser.add_argument("--data-dir", type=Path, default=DATA_RAW_DIR, help="Directory holding the 5 input CSVs")
    args = parser.parse_args()

    t_start = time.perf_counter()
    cfg = load_config()

    print("=== PredictIQ Marketing — Automated Pipeline ===")
    if not args.skip_simulate and args.data_dir == DATA_RAW_DIR:
        print("\n[Step 1/6] Simulating 10,000-customer hybrid subscription dataset...")
        counts = simulate_dataset(args.data_dir, cfg)
        print("  Done:", counts)
    else:
        print(f"\n[Step 1/6] Using existing CSV data in {args.data_dir}")

    print("\n[Step 2/6] Validating schemas (Pydantic v2) & loading SQLite warehouse...")
    val = validate_and_load(args.data_dir, cfg=cfg)
    print(f"  Passed! {val['error_count']} errors | Revenue: ${val['plausibility_checks']['total_paid_net_revenue']:,.2f}")

    print("\n[Step 3/6] Building point-in-time SQL feature snapshots...")
    feats = build_all_snapshots(cfg=cfg)
    print(f"  Snapshots: {feats['counts']} | Collinear pairs flagged: {len(feats['collinear_pairs_ge_090'])}")

    print("\n[Step 4/6] Training & scoring Capabilities 1–5...")
    metrics = run_all_models(cfg=cfg)
    print(f"  Churn ROC-AUC: {metrics['churn']['contractual_60d']['calibrated_balanced_roc_auc']} | "
          f"PR-AUC: {metrics['churn']['contractual_60d']['calibrated_balanced_pr_auc']}")

    print("\n[Step 5/6] Running Recommendation Engine & Business Rules (P0–P6)...")
    rec = run_recommendations(cfg=cfg)
    print(f"  Action queue saved! Expected incremental lift: ${rec['total_expected_incremental_margin_usd']:,.2f}")

    print("\n[Step 6/6] Running Data & Prediction Drift Monitoring (PSI / KS)...")
    mon = run_monitoring()
    print(f"  Overall status: {mon['overall_status']} (max PSI={mon['max_psi']})")

    elapsed = time.perf_counter() - t_start
    print(f"\n=== Pipeline finished cleanly in {elapsed:.1f}s ===")


if __name__ == "__main__":
    main()
