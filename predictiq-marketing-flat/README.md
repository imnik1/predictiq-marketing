# PredictIQ Marketing

**Live Interactive Dashboard:** https://imnik1.github.io/predictiq-marketing/

An end-to-end **predictive marketing decision engine** for a 10,000-customer hybrid subscription business (recurring subscription box + one-off / replenishment add-ons). Raw transaction and event tables go in; validated predictions, signed risk drivers, data-drift checks, and **CRM-ready marketing actions** come out.

> Automated weekly runs and leakage/rule tests execute via [`.github/workflows/pipeline.yml`](.github/workflows/pipeline.yml) (every Monday at 06:00 UTC / 11:30 AM IST, or manually from the **Actions** tab).

## What It Delivers (6 Capabilities)
1. **Customer Segmentation** — K-Means++ on `log1p`-scaled RFM, discount share, skincare orders, and subscription status (5 named business personas; Silhouette `0.414`).
2. **Purchase Behaviour Prediction** — Empirical Bayes smoothed replenishment cycle timing + per-category 60-day propensity models (`Hit Rate@2 = 85.6%`).
3. **Margin-Based CLV Estimation (12m)** — Split cleanly into **Shifted-Beta-Geometric (sBG)** for contractual subscribers (Fader & Hardie, 2007) + **BG/NBD & Gamma-Gamma** for non-contractual/add-on spend (Fader, Hardie & Lee, 2005). Top decile delivers **4.03× average holdout revenue**.
4. **Churn Prediction & Survival Curves** — Separate **contractual 60-day churn** (Platt-calibrated, class-weighted, no SMOTE) and **non-contractual 90-day dormancy**, with signed log-odds risk drivers and 30/60/90/180-day survival curves.
5. **Repeat Purchase Probability (60d)** — Non-subscription / add-on order probability beating the BG/NBD Poisson baseline (`ROC-AUC 0.875 vs 0.871`, `Brier 0.105 vs 0.115`).
6. **Prioritized Marketing Recommendations (`P0–P6`)** — Item co-purchase affinity + margin guardrails + 10% randomized A/B holdout control group.

### Two Built-In Concrete Cases
- **45-Day Skincare Replenishment (`C01331`):** Smooths personal reorder cycle (`39.9d` across 16 orders), subtracts shipping lead time (4d) + buffer (4d), fires a **0%-discount Day 31 reminder** — and suppresses refill nags if the customer is already on active 45-day auto-ship (switching to cross-sell instead).
- **90-Day Silent Customer (`C06673` & `C05089`):** Separates active quarterly/long-cycle subscribers (**suppressed — normal!**), drifting/paused active subscribers (**P2 proactive save / cadence shift**), cancelled/lapsed high-CLV buyers (**P4 3-step win-back**), and low-CLV silent buyers (**sunsetted to protect margin**).

## Quick Start (Zero External Downloads)
Core pipeline uses **Python 3.12 stdlib + SQLite 3.45.1 + Pydantic v2** (optional PyPI upgrade stack in `requirements-ml-upgrade.txt`).

```bash
# 1. Run the full automated pipeline (simulate -> validate -> features -> train -> recommend -> monitor)
python3 -m src.run_pipeline

# 2. Bring your own 5 CSV tables later (customers, subscriptions, transactions, order_items, events)
python3 -m src.run_pipeline --skip-simulate --data-dir /path/to/your/csvs

# 3. Run automated leakage & business-rule tests
python3 -m unittest discover -s tests -v

# 4. Serve predictions & action queues via FastAPI (optional)
uvicorn app.api:app --reload --port 8000
```

> **Live API deployment (Render):** Use Build Command `pip install -r requirements.txt && python3 -m src.run_pipeline` and Start Command `uvicorn app.api:app --host 0.0.0.0 --port $PORT`. Running the pipeline during build generates `reports/action_queue.csv` required by `/queue` and `/customers/{id}`.

## Honest Holdout Results (`2026-10-31` → `2026-12-31`)
| Capability | Metric | Baseline | Model |
|---|---|---|---|
| Contractual Churn (60d, n=2,469, 5.59% base) | ROC-AUC / PR-AUC | `0.512 / 0.056` | **`0.691 / 0.154`** (2.75× lift) |
| Churn Calibration | Brier Score | `0.1532` (raw balanced) | **`0.0508`** (Platt) |
| Top 10% / 20% Risk Queue Recall | Recall@K | `10% / 20%` | **`25.4% / 43.5%`** |
| Non-Contractual Lapse (90d, n=7,506) | ROC-AUC / PR-AUC | — | **`0.897 / 0.977`** |
| CLV Ranking (non-sub holdout) | Spearman ρ / D1 Lift | `0.00 / 1.00×` | **`0.518 / 4.03×`** |
| Repeat Purchase (60d) | ROC-AUC / Brier | `0.871 / 0.115` | **`0.875 / 0.105`** |
| Next Category Propensity | Hit Rate@2 | — | **`85.6%`** |
| Cycle Timing (mixed buyers, n=1,615) | MAE (days) | `30.79 d` | **`30.73 d`** *(honest tie on noisy mix)* |

*(Note: Raw accuracy on 5.59% churn is 94.4% for a useless "never churn" model — PR-AUC, Recall@K, and Brier Score are reported instead.)*

## Honest Limitations & Next Steps
- **Synthetic data:** All headline metrics come from a simulated 10,000-customer dataset with injected noise, promo shocks, and soft payment declines. Validate on real exports (e.g., UCI Online Retail II, Dunnhumby, or company Shopify/Stripe data) before production rollout.
- **Collinearity & interpretability:** `reports/feature_audit.json` flagged redundant pairs (`r >= 0.90`: monetary vs. margin `0.9998`, tenure vs. renewals `0.9496`, promo share vs. avg discount `0.9666`). Those duplicates were removed from churn risk-driver attribution.
- **Causal lift:** Estimated ROI (`$27,221` under planning assumptions) is **not** causal proof until compared against the built-in **10% randomized holdout control group** (`851` customers) during live campaigns.
- **Transfer to other industries:** Drop `subscriptions` for pure **e-commerce** / **retail** (keep `P(Alive)` and lapse models); shorten replenishment windows from 45d to **7–21d** for **FMCG**; add `store_id` for brick-and-mortar.

## Project Structure
- `configs/config.json` — Central business thresholds, promo windows, snapshot dates, margins
- `src/simulate_data.py` — 10,000-customer 5-table simulator (24 months)
- `src/validate_data.py` — Pydantic v2 schema gate, SQLite loader & 7 plausibility checks
- `src/build_features.py` — Point-in-time SQL feature store (`T0` wall) & collinearity audit
- `src/models.py` — Capabilities 1–5 (K-Means++, EB cycle, sBG, BG/NBD, churn + calibration + survival)
- `src/recommend.py` — Co-purchase affinity & `P0–P6` decision engine → `reports/action_queue.csv`
- `src/monitor.py` — PSI & tie-safe KS drift monitoring → `reports/drift_report.json`
- `src/run_pipeline.py` — One-command automated end-to-end runner
- `app/api.py` — FastAPI REST service (`/health`, `/summary`, `/queue`, `/customers/{id}`)
- `tests/test_no_leakage.py` — Automated leakage & concrete-case test suite
- `docs/decision_log.md` — Engineering & analytics judgement log
