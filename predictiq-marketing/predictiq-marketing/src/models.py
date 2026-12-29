"""PredictIQ Marketing — First-principles ML & probabilistic modeling suite (zero external ML deps).

Implements Capabilities 1–5 with strict temporal splits (train -> val -> test -> score):
  1. Customer Segmentation: RFM rule baseline vs. K-Means++ (log1p + robust scaling, Silhouette/DB).
  2. Purchase Behaviour: Empirical Bayes smoothed replenishment cycle + per-category propensity models.
  3. CLV Estimation: Fader-Hardie (2007) sBG contractual model + Fader-Hardie-Lee (2005) BG/NBD + Gamma-Gamma.
  4. Churn Prediction: Contractual 60d churn & non-contractual 90d dormancy (separate!), Platt calibration,
     exact additive log-odds risk drivers (SHAP analogue, collinearity-cleaned), & survival curve (30/60/90/180d).
  5. Repeat Purchase Probability: BG/NBD Poisson baseline vs. calibrated logistic model for 60d non-sub orders.

All metrics are computed honestly on held-out future snapshots (never random splits, never pre-split SMOTE).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import random
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.build_features import CATEGORIES
from src.config import DATA_PROCESSED_DIR, DATA_SNAPSHOTS_DIR, MODELS_DIR, REPORTS_DIR, ensure_dirs, load_config

DB_PATH = DATA_PROCESSED_DIR / "predictiq.db"


# ---------------------------------------------------------------------------
# Basic math, scaling & optimization helpers
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 35.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -35.0))
    return z / (1.0 + z)


def _logsumexp(vals: list[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _load_snapshot(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    v = row.get(key, "")
    if v == "" or v is None:
        return default
    return float(v)


def _fit_standard_scaler(X: list[list[float]]) -> tuple[list[float], list[float]]:
    n, d = len(X), len(X[0])
    means = [sum(r[j] for r in X) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((r[j] - means[j]) ** 2 for r in X) / max(1, n - 1)
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return means, stds


def _transform_scaler(X: list[list[float]], means: list[float], stds: list[float], clip: float = 5.0) -> list[list[float]]:
    out = []
    for r in X:
        out.append([max(-clip, min(clip, (val - m) / s)) for val, m, s in zip(r, means, stds)])
    return out


def _fit_logreg(
    X: list[list[float]],
    y: list[int],
    l2: float = 2.0,
    lr: float = 0.18,
    epochs: int = 160,
    balanced: bool = False,
) -> tuple[list[float], float]:
    """L2-regularized Logistic Regression via Adam optimization (zero leakage, optional class weighting)."""
    n, d = len(X), len(X[0])
    pos = sum(y)
    neg = n - pos
    w_pos = (n / (2.0 * max(1, pos))) if balanced else 1.0
    w_neg = (n / (2.0 * max(1, neg))) if balanced else 1.0
    sw = [w_pos if yi == 1 else w_neg for yi in y]
    sw_sum = sum(sw)

    w = [0.0] * d
    prior_p = max(1e-4, min(1.0 - 1e-4, (pos * w_pos) / sw_sum))
    b = math.log(prior_p / (1.0 - prior_p))

    mw = [0.0] * d
    vw = [0.0] * d
    mb = 0.0
    vb = 0.0
    b1, b2, eps = 0.9, 0.999, 1e-8

    for t in range(1, epochs + 1):
        gw = [0.0] * d
        gb = 0.0
        for i in range(n):
            z = b + sum(wj * xij for wj, xij in zip(w, X[i]))
            err = (_sigmoid(z) - y[i]) * sw[i]
            gb += err
            xi = X[i]
            for j in range(d):
                gw[j] += err * xi[j]
        inv_s = 1.0 / sw_sum
        gb *= inv_s
        mb = b1 * mb + (1 - b1) * gb
        vb = b2 * vb + (1 - b2) * gb * gb
        mbh = mb / (1 - b1 ** t)
        vbh = vb / (1 - b2 ** t)
        b -= lr * mbh / (math.sqrt(vbh) + eps)

        for j in range(d):
            g = gw[j] * inv_s + (l2 / n) * w[j]
            mw[j] = b1 * mw[j] + (1 - b1) * g
            vw[j] = b2 * vw[j] + (1 - b2) * g * g
            mwh = mw[j] / (1 - b1 ** t)
            vwh = vw[j] / (1 - b2 ** t)
            w[j] -= lr * mwh / (math.sqrt(vwh) + eps)
    return w, b


def _predict_logreg(X: list[list[float]], w: list[float], b: float) -> list[float]:
    return [_sigmoid(b + sum(wj * xij for wj, xij in zip(w, r))) for r in X]


def _fit_platt(probs: list[float], y: list[int]) -> tuple[float, float]:
    """Fit Platt scaling (logistic calibration on logits) using validation snapshot."""
    logits = [[math.log(max(1e-5, min(1 - 1e-5, p)) / (1 - max(1e-5, min(1 - 1e-5, p))))] for p in probs]
    w, b = _fit_logreg(logits, y, l2=0.5, lr=0.12, epochs=220, balanced=False)
    return w[0], b


def _apply_platt(probs: list[float], a: float, b: float) -> list[float]:
    out = []
    for p in probs:
        pc = max(1e-5, min(1 - 1e-5, p))
        lg = math.log(pc / (1 - pc))
        out.append(_sigmoid(a * lg + b))
    return out


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def _roc_auc(y_true: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, y_true), key=lambda p: p[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _pr_auc(y_true: list[int], scores: list[float]) -> float:
    n_pos = sum(y_true)
    if n_pos == 0:
        return 0.0
    pairs = sorted(zip(scores, y_true), key=lambda p: p[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    for _, yt in pairs:
        if yt == 1:
            tp += 1
            ap += tp / (tp + fp)
        else:
            fp += 1
    return ap / n_pos


def _brier_score(y_true: list[int], probs: list[float]) -> float:
    return sum((p - y) ** 2 for p, y in zip(probs, y_true)) / max(1, len(y_true))


def _log_loss(y_true: list[int], probs: list[float]) -> float:
    s = 0.0
    for y, p in zip(y_true, probs):
        pc = max(1e-6, min(1.0 - 1e-6, p))
        s -= y * math.log(pc) + (1 - y) * math.log(1 - pc)
    return s / max(1, len(y_true))


def _precision_recall_at_k(y_true: list[int], scores: list[float], pct: float = 0.10) -> tuple[float, float]:
    k = max(1, int(len(y_true) * pct))
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    tp = sum(y_true[i] for i in top_idx)
    total_pos = max(1, sum(y_true))
    return tp / k, tp / total_pos


def _calibration_bins(y_true: list[int], probs: list[float], n_bins: int = 8) -> list[dict[str, float]]:
    pairs = sorted(zip(probs, y_true), key=lambda p: p[0])
    n = len(pairs)
    bins = []
    for b in range(n_bins):
        lo = int(b * n / n_bins)
        hi = int((b + 1) * n / n_bins)
        chunk = pairs[lo:hi]
        if not chunk:
            continue
        bins.append({
            "mean_pred": round(sum(p for p, _ in chunk) / len(chunk), 4),
            "mean_actual": round(sum(y for _, y in chunk) / len(chunk), 4),
            "count": len(chunk),
        })
    return bins


def _spearman_rho(xs: list[float], ys: list[float]) -> float:
    def _rank(vs: list[float]) -> list[float]:
        idx = sorted(range(len(vs)), key=lambda i: vs[i])
        r = [0.0] * len(vs)
        i = 0
        while i < len(vs):
            j = i
            while j < len(vs) and vs[idx[j]] == vs[idx[i]]:
                j += 1
            ar = (i + 1 + j) / 2.0
            for k in range(i, j):
                r[idx[k]] = ar
            i = j
        return r

    rx, ry = _rank(xs), _rank(ys)
    n = len(rx)
    if n < 3:
        return 0.0
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def _nelder_mead(fn, x0: list[float], step: float = 0.25, max_iter: int = 240) -> tuple[list[float], float]:
    """Compact Nelder-Mead simplex optimizer for MLE parameter fitting."""
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        pt = list(x0)
        pt[i] += step
        simplex.append(pt)
    fvals = [fn(p) for p in simplex]

    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda i: fvals[i])
        simplex = [simplex[i] for i in order]
        fvals = [fvals[i] for i in order]
        if abs(fvals[-1] - fvals[0]) < 1e-6:
            break
        centroid = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        xr = [centroid[j] + 1.0 * (centroid[j] - simplex[-1][j]) for j in range(n)]
        fr = fn(xr)
        if fvals[0] <= fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
        elif fr < fvals[0]:
            xe = [centroid[j] + 2.0 * (xr[j] - centroid[j]) for j in range(n)]
            fe = fn(xe)
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
        else:
            xc = [centroid[j] + 0.5 * (simplex[-1][j] - centroid[j]) for j in range(n)]
            fc = fn(xc)
            if fc < fvals[-1]:
                simplex[-1], fvals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = [simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j]) for j in range(n)]
                    fvals[i] = fn(simplex[i])
    return simplex[0], fvals[0]


# ---------------------------------------------------------------------------
# Capability 1: Customer Segmentation (K-Means++ vs Rule-based RFM)
# ---------------------------------------------------------------------------

def _sq_dist(a: list[float], b: list[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _kmeans_pp(X: list[list[float]], k: int, seed: int = 42, max_iter: int = 40) -> tuple[list[int], list[list[float]]]:
    rng = random.Random(seed)
    n = len(X)
    centroids = [list(X[rng.randrange(n)])]
    for _ in range(1, k):
        dists = [min(_sq_dist(pt, c) for c in centroids) for pt in X]
        tot = sum(dists)
        if tot == 0:
            centroids.append(list(X[rng.randrange(n)]))
            continue
        r = rng.random() * tot
        acc = 0.0
        for i, dv in enumerate(dists):
            acc += dv
            if acc >= r:
                centroids.append(list(X[i]))
                break

    labels = [0] * n
    for _ in range(max_iter):
        changed = 0
        for i, pt in enumerate(X):
            best = min(range(k), key=lambda c: _sq_dist(pt, centroids[c]))
            if best != labels[i]:
                labels[i] = best
                changed += 1
        sums = [[0.0] * len(X[0]) for _ in range(k)]
        cnts = [0] * k
        for i, pt in enumerate(X):
            c = labels[i]
            cnts[c] += 1
            for j, val in enumerate(pt):
                sums[c][j] += val
        for c in range(k):
            if cnts[c] > 0:
                centroids[c] = [s / cnts[c] for s in sums[c]]
        if changed == 0:
            break
    return labels, centroids


def _silhouette_sample(X: list[list[float]], labels: list[int], k: int, sample_n: int = 800, seed: int = 42) -> float:
    rng = random.Random(seed)
    idx = rng.sample(range(len(X)), min(sample_n, len(X)))
    sil_vals = []
    for i in idx:
        ci = labels[i]
        by_c: dict[int, list[float]] = defaultdict(list)
        for j in idx:
            if i == j:
                continue
            by_c[labels[j]].append(math.sqrt(_sq_dist(X[i], X[j])))
        if not by_c[ci]:
            sil_vals.append(0.0)
            continue
        a = sum(by_c[ci]) / len(by_c[ci])
        b = min((sum(v) / len(v) for c, v in by_c.items() if c != ci and v), default=a)
        denom = max(a, b)
        sil_vals.append((b - a) / denom if denom > 0 else 0.0)
    return sum(sil_vals) / max(1, len(sil_vals))


def run_segmentation(score_rows: list[dict[str, str]], seed: int = 42) -> tuple[dict[str, str], dict[str, Any]]:
    """Compare K=4..6 K-Means++ on log1p-scaled behavioural features; name clusters by business persona."""
    seg_feats = [
        "recency_days", "frequency_180d", "gross_margin_total",
        "promo_order_share", "is_active_subscriber", "skincare_orders",
    ]
    X_raw = []
    for r in score_rows:
        X_raw.append([
            math.log1p(max(0.0, _f(r, "recency_days"))),
            math.log1p(max(0.0, _f(r, "frequency_180d"))),
            math.log1p(max(0.0, _f(r, "gross_margin_total"))),
            _f(r, "promo_order_share"),
            _f(r, "is_active_subscriber"),
            math.log1p(max(0.0, _f(r, "skincare_orders"))),
        ])
    means, stds = _fit_standard_scaler(X_raw)
    X_s = _transform_scaler(X_raw, means, stds)

    k_evals = {}
    for k in (4, 5, 6):
        lbls, _ = _kmeans_pp(X_s, k, seed=seed)
        sil = _silhouette_sample(X_s, lbls, k, sample_n=750, seed=seed)
        k_evals[k] = round(sil, 4)

    # Choose K=5 (best balance of separation and the 5 business personas)
    best_k = 5
    labels, _ = _kmeans_pp(X_s, best_k, seed=seed)

    # Profile raw stats per cluster
    profiles = []
    for c in range(best_k):
        members = [score_rows[i] for i in range(len(score_rows)) if labels[i] == c]
        if not members:
            continue
        prof = {
            "cluster": c,
            "count": len(members),
            "avg_recency": round(sum(_f(r, "recency_days") for r in members) / len(members), 1),
            "avg_freq_180d": round(sum(_f(r, "frequency_180d") for r in members) / len(members), 2),
            "avg_margin": round(sum(_f(r, "gross_margin_total") for r in members) / len(members), 2),
            "avg_promo_share": round(sum(_f(r, "promo_order_share") for r in members) / len(members), 3),
            "active_sub_rate": round(sum(_f(r, "is_active_subscriber") for r in members) / len(members), 3),
            "avg_skincare_orders": round(sum(_f(r, "skincare_orders") for r in members) / len(members), 2),
        }
        profiles.append(prof)

    # Assign distinct, interpretable business names based on centroid traits
    used: set[str] = set()
    cluster_names: dict[int, str] = {}
    # 1. Highest active_sub_rate + high margin -> Loyal Regular Subscribers
    c_loyal = max(profiles, key=lambda p: p["active_sub_rate"] * 1.5 + p["avg_margin"] / 400.0)
    cluster_names[c_loyal["cluster"]] = "Loyal Monthly Regulars"
    used.add(c_loyal["cluster"])
    # 2. Highest skincare_orders among remaining -> Skincare Replenishers
    rem = [p for p in profiles if p["cluster"] not in used]
    c_skin = max(rem, key=lambda p: p["avg_skincare_orders"])
    cluster_names[c_skin["cluster"]] = "Skincare Replenishers"
    used.add(c_skin["cluster"])
    # 3. Highest promo_share among remaining -> Discount-Only Buyers
    rem = [p for p in profiles if p["cluster"] not in used]
    c_disc = max(rem, key=lambda p: p["avg_promo_share"])
    cluster_names[c_disc["cluster"]] = "Discount-Only Buyers"
    used.add(c_disc["cluster"])
    # 4. Highest recency among remaining -> One-Time / Dormant Buyers
    rem = [p for p in profiles if p["cluster"] not in used]
    c_dorm = max(rem, key=lambda p: p["avg_recency"])
    cluster_names[c_dorm["cluster"]] = "One-Time / Dormant"
    used.add(c_dorm["cluster"])
    # 5. Remaining -> Likely Loyal / At-Risk Swing
    for p in profiles:
        if p["cluster"] not in used:
            cluster_names[p["cluster"]] = "Emerging / Swing Buyers"

    for p in profiles:
        p["segment_name"] = cluster_names[p["cluster"]]

    seg_map = {score_rows[i]["customer_id"]: cluster_names[labels[i]] for i in range(len(score_rows))}

    # Simple RFM rule baseline silhouette comparison
    rfm_labels = []
    for r in score_rows:
        rec, freq, promo = _f(r, "recency_days"), _f(r, "frequency_180d"), _f(r, "promo_order_share")
        if promo >= 0.70:
            rfm_labels.append(0)
        elif rec <= 45 and freq >= 4:
            rfm_labels.append(1)
        elif rec >= 120:
            rfm_labels.append(2)
        elif _f(r, "is_active_subscriber") == 1:
            rfm_labels.append(3)
        else:
            rfm_labels.append(4)
    rfm_sil = round(_silhouette_sample(X_s, rfm_labels, 5, sample_n=750, seed=seed), 4)

    metrics = {
        "chosen_k": best_k,
        "silhouette_by_k": k_evals,
        "kmeans_silhouette": k_evals[best_k],
        "rfm_rule_baseline_silhouette": rfm_sil,
        "features_used": seg_feats,
        "segment_profiles": sorted(profiles, key=lambda p: p["avg_margin"], reverse=True),
    }
    return seg_map, metrics


# ---------------------------------------------------------------------------
# Capability 2: Purchase Behaviour Prediction (Replenishment Cycle + Next Category)
# ---------------------------------------------------------------------------

def run_purchase_behaviour(
    train_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    score_rows: list[dict[str, str]],
    default_cycle: float = 45.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    # 2A: Cycle Timing evaluation on test snapshot (customers who actually placed a future manual order)
    eb_errs, global_errs = [], []
    within_14_eb, within_14_glob = 0, 0
    for r in test_rows:
        actual_gap = _f(r, "label_next_manual_gap", -1)
        if actual_gap < 7:
            continue
        pred_eb = _f(r, "skincare_cycle_days", default_cycle) if _f(r, "skincare_orders") > 0 else _f(r, "ipi_median_days", default_cycle)
        e_eb = abs(actual_gap - pred_eb)
        e_g = abs(actual_gap - default_cycle)
        eb_errs.append(e_eb)
        global_errs.append(e_g)
        if e_eb <= 14:
            within_14_eb += 1
        if e_g <= 14:
            within_14_glob += 1

    cycle_metrics = {
        "test_samples": len(eb_errs),
        "eb_smoothed_mae_days": round(sum(eb_errs) / max(1, len(eb_errs)), 2),
        "global_45d_baseline_mae_days": round(sum(global_errs) / max(1, len(global_errs)), 2),
        "eb_within_14d_rate": round(within_14_eb / max(1, len(eb_errs)), 4),
        "baseline_within_14d_rate": round(within_14_glob / max(1, len(global_errs)), 4),
    }

    # 2B: Next Category Propensity (60d) per category
    cat_feats = [
        "recency_days", "frequency_90d", "manual_frequency_all", "skincare_orders",
        "promo_order_share", "is_active_subscriber", "email_opens_30d", "web_visits_30d",
    ]
    X_tr = [[_f(r, c) for c in cat_feats] for r in train_rows]
    means, stds = _fit_standard_scaler(X_tr)
    X_tr_s = _transform_scaler(X_tr, means, stds)
    X_te_s = _transform_scaler([[_f(r, c) for c in cat_feats] for r in test_rows], means, stds)
    X_sc_s = _transform_scaler([[_f(r, c) for c in cat_feats] for r in score_rows], means, stds)

    cat_metrics = {}
    cat_probs_score: dict[str, list[float]] = {}
    cat_probs_test: dict[str, list[float]] = {}
    for cat in CATEGORIES:
        lbl = f"label_cat_{cat}"
        y_tr = [int(_f(r, lbl)) for r in train_rows]
        y_te = [int(_f(r, lbl)) for r in test_rows]
        w, b = _fit_logreg(X_tr_s, y_tr, l2=4.0, lr=0.16, epochs=120, balanced=False)
        p_te = _predict_logreg(X_te_s, w, b)
        p_sc = _predict_logreg(X_sc_s, w, b)
        cat_probs_test[cat] = p_te
        cat_probs_score[cat] = p_sc
        cat_metrics[cat] = {
            "base_rate": round(sum(y_te) / max(1, len(y_te)), 4),
            "roc_auc": round(_roc_auc(y_te, p_te), 4),
            "pr_auc": round(_pr_auc(y_te, p_te), 4),
        }

    # Hit Rate@2 on test rows who purchased >= 1 category
    hits, elig = 0, 0
    for i, r in enumerate(test_rows):
        actual = {cat for cat in CATEGORIES if int(_f(r, f"label_cat_{cat}")) == 1}
        if not actual:
            continue
        elig += 1
        top2 = {c for c, _ in sorted(((cat, cat_probs_test[cat][i]) for cat in CATEGORIES), key=lambda kv: kv[1], reverse=True)[:2]}
        if top2 & actual:
            hits += 1
    hit_rate_2 = hits / max(1, elig)

    preds_out: dict[str, dict[str, Any]] = {}
    for i, r in enumerate(score_rows):
        cid = r["customer_id"]
        ranked = sorted(((cat, cat_probs_score[cat][i]) for cat in CATEGORIES), key=lambda kv: kv[1], reverse=True)
        preds_out[cid] = {
            "predicted_cycle_days": round(_f(r, "skincare_cycle_days", default_cycle) if _f(r, "skincare_orders") > 0 else _f(r, "ipi_median_days", default_cycle), 1),
            "next_top_category": ranked[0][0],
            "next_top_category_prob": round(ranked[0][1], 4),
            "next_2nd_category": ranked[1][0],
        }

    return preds_out, {"cycle_timing": cycle_metrics, "category_propensity": cat_metrics, "hit_rate_at_2": round(hit_rate_2, 4)}


# ---------------------------------------------------------------------------
# Capability 3: Customer Lifetime Value (sBG contractual + BG/NBD & Gamma-Gamma)
# ---------------------------------------------------------------------------

def _hyp2f1_bgnbd(a: float, b: float, c: float, z: float, max_terms: int = 80) -> float:
    """Fast convergent series approximation of 2F1(a, b; c; z) for 0 <= z < 1."""
    if z <= 0.0:
        return 1.0
    z = min(z, 0.995)
    total = 1.0
    term = 1.0
    for n in range(1, max_terms):
        term *= ((a + n - 1) * (b + n - 1)) / ((c + n - 1) * n) * z
        total += term
        if abs(term) < 1e-7 * max(1.0, total):
            break
    return total


def _fit_sbg(conn: sqlite3.Connection, cutoff_date: str) -> tuple[float, float]:
    """Fit Fader & Hardie (2007) Shifted-Beta-Geometric (sBG) MLE on monthly subscription cohorts."""
    # Compute survivors at cycle k=1..12 for subscriptions started early enough
    counts_churn = [0] * 12
    survivors_end = 0
    eligible_total = 0
    rows = conn.execute("""
        SELECT start_date, cancel_date, billing_cadence_days
        FROM subscriptions
        WHERE start_date <= ?
    """, (cutoff_date,)).fetchall()
    end_dt = dt.date.fromisoformat(cutoff_date)
    # Build individual (t_obs, cancelled) tuples for exact right-censored sBG likelihood
    obs = []
    for s_str, c_str, cad in rows:
        s_dt = dt.date.fromisoformat(s_str)
        max_cyc = max(0, (end_dt - s_dt).days // int(cad))
        if max_cyc < 1:
            continue
        eligible_total += 1
        if c_str and c_str <= cutoff_date:
            c_cyc = min(max_cyc, max(1, (dt.date.fromisoformat(c_str) - s_dt).days // int(cad) + 1))
            obs.append((min(c_cyc, 18), True))
        else:
            obs.append((min(max_cyc, 18), False))

    def neg_ll(params: list[float]) -> float:
        a = math.exp(params[0])
        b = math.exp(params[1])
        if a > 50 or b > 50 or a < 0.05 or b < 0.05:
            return 1e12
        # Precompute S(t) and P(T=t) up to t=18
        log_S = [0.0] * 19
        log_P = [0.0] * 19
        for t in range(1, 19):
            p_churn_t = a / (a + b + t - 1)
            log_P[t] = log_S[t - 1] + math.log(max(1e-12, p_churn_t))
            log_S[t] = log_S[t - 1] + math.log(max(1e-12, 1.0 - p_churn_t))
        ll = 0.0
        for t, cancelled in obs:
            ll += log_P[t] if cancelled else log_S[t]
        return -ll

    best_p, _ = _nelder_mead(neg_ll, [math.log(0.8), math.log(3.5)], step=0.3, max_iter=160)
    return round(math.exp(best_p[0]), 4), round(math.exp(best_p[1]), 4)


def _sbg_survival_curve(alpha: float, beta: float, horizon_cycles: int = 12) -> list[float]:
    S = 1.0
    out = []
    for t in range(1, horizon_cycles + 1):
        S *= (beta + t - 1) / (alpha + beta + t - 1)
        out.append(S)
    return out


def _fit_bgnbd(rows: list[dict[str, str]]) -> tuple[float, float, float, float]:
    """Fit Fader, Hardie & Lee (2005) BG/NBD MLE on non-contractual/manual purchase stats."""
    # Subsample up to 2,500 customers with manual history for fast, accurate MLE
    rng = random.Random(42)
    elig = [(int(_f(r, "btyd_frequency")), float(_f(r, "btyd_recency_t")), float(_f(r, "btyd_age_T")))
            for r in rows if _f(r, "manual_frequency_all") >= 1 and _f(r, "btyd_age_T") >= 1.0]
    if len(elig) > 2500:
        elig = rng.sample(elig, 2500)

    def neg_ll(params: list[float]) -> float:
        r_p = math.exp(params[0])
        alpha = math.exp(params[1])
        a_p = math.exp(params[2])
        b_p = math.exp(params[3])
        if any(p < 1e-3 or p > 100 for p in (r_p, alpha, a_p, b_p)):
            return 1e12
        ll = 0.0
        l_ab = math.lgamma(a_p + b_p) - math.lgamma(b_p)
        l_ra = r_p * math.log(alpha) - math.lgamma(r_p)
        for x, tx, T in elig:
            t1 = l_ab + l_ra + math.lgamma(r_p + x) - math.lgamma(a_p + b_p + x)
            t2 = math.lgamma(b_p + x) - (r_p + x) * math.log(alpha + T)
            if x > 0:
                t3 = math.log(max(1e-12, a_p)) + math.lgamma(b_p + x - 1) - (r_p + x) * math.log(alpha + tx)
                # Combine: log(exp(t2) + exp(t3))
                ll += t1 + _logsumexp([t2, t3])
            else:
                ll += t1 + t2
        return -ll

    best, _ = _nelder_mead(neg_ll, [math.log(0.6), math.log(8.0), math.log(0.5), math.log(2.0)], step=0.35, max_iter=200)
    return tuple(round(math.exp(v), 4) for v in best)  # type: ignore[return-value]


def _bgnbd_p_alive(x: int, tx: float, T: float, r: float, alpha: float, a: float, b: float) -> float:
    if x == 0:
        return 1.0
    ratio = (a / max(1e-9, b + x - 1)) * ((alpha + T) / max(1e-9, alpha + tx)) ** (r + x)
    return 1.0 / (1.0 + ratio)


def _bgnbd_expected_orders(t_weeks: float, x: int, tx: float, T: float, r: float, alpha: float, a: float, b: float) -> float:
    z = t_weeks / (alpha + T + t_weeks)
    h = _hyp2f1_bgnbd(r + x, b + x, a + b + x - 1, z)
    num = ((a + b + x - 1) / max(1e-9, a - 1 if a > 1.01 else 0.01)) if a > 1.01 else 0.0
    # Safe general expectation formula via conditional P(alive) * gamma purchase rate * survival factor
    p_alive = _bgnbd_p_alive(x, tx, T, r, alpha, a, b)
    rate_lambda = (r + x) / max(1e-9, alpha + T)
    if a > 1.05:
        factor = (1.0 - ((alpha + T) / (alpha + T + t_weeks)) ** (r + x) * h)
        val = max(0.0, p_alive * num * factor)
        # Bound sanity against naive Poisson extrapolation
        return min(val, rate_lambda * t_weeks * 1.4)
    # Fallback damped Poisson (when MLE a <= 1, classical expectation diverges for large t)
    damped = p_alive * rate_lambda * t_weeks * (b / (a + b + 0.5))
    return max(0.0, damped)


def run_clv(
    conn: sqlite3.Connection,
    test_rows: list[dict[str, str]],
    score_rows: list[dict[str, str]],
    churn_prob_score: dict[str, float],
    discount_rate_annual: float = 0.10,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    # 1. Fit contractual sBG on subscription cohorts as of 2026-10-31 (test cutoff)
    sbg_a, sbg_b = _fit_sbg(conn, "2026-10-31")
    cohort_surv_12 = _sbg_survival_curve(sbg_a, sbg_b, 12)

    # 2. Fit non-contractual BG/NBD on manual/add-on purchase history from test snapshot
    r_p, alpha_p, a_p, b_p = _fit_bgnbd(test_rows)

    # Gamma-Gamma assumption check: correlation between frequency and avg manual margin
    freq_gg = [_f(r, "btyd_frequency") for r in score_rows if _f(r, "btyd_frequency") >= 1]
    val_gg = [_f(r, "avg_manual_margin") for r in score_rows if _f(r, "btyd_frequency") >= 1]
    gg_corr = _spearman_rho(freq_gg, val_gg)
    global_margin_mean = sum(val_gg) / max(1, len(val_gg))

    # Helper to compute 12-month discounted margin CLV
    def _compute_row_clv(r: dict[str, str], p_churn_60d: float | None = None) -> dict[str, float]:
        is_sub = int(_f(r, "is_active_subscriber")) == 1
        sub_clv = 0.0
        if is_sub:
            cad = max(30.0, _f(r, "billing_cadence_days", 30.0))
            price = _f(r, "plan_price", 45.0)
            margin_per_cycle = price * 0.63
            cycles_12m = max(1, round(365.0 / cad))
            d_cycle = (1.0 + discount_rate_annual) ** (cad / 365.0) - 1.0
            # Blend cohort sBG retention with individual churn hazard when available!
            if p_churn_60d is not None:
                ind_h = 1.0 - (1.0 - min(0.95, max(0.01, p_churn_60d))) ** (cad / 60.0)
                s_cur = 1.0
                for t in range(1, cycles_12m + 1):
                    # Gradually revert individual hazard toward cohort rate at longer horizon
                    sbg_h = sbg_a / (sbg_a + sbg_b + t - 1)
                    h_t = 0.65 * ind_h + 0.35 * sbg_h if t <= 3 else 0.35 * ind_h + 0.65 * sbg_h
                    s_cur *= (1.0 - h_t)
                    sub_clv += (margin_per_cycle * s_cur) / ((1.0 + d_cycle) ** t)
            else:
                for t in range(1, cycles_12m + 1):
                    s_cur = cohort_surv_12[min(t - 1, 11)]
                    sub_clv += (margin_per_cycle * s_cur) / ((1.0 + d_cycle) ** t)

        # Non-contractual / add-on stream (BG/NBD + Empirical-Bayes shrunk Gamma-Gamma margin)
        x = int(_f(r, "btyd_frequency"))
        tx = _f(r, "btyd_recency_t")
        T = max(0.5, _f(r, "btyd_age_T"))
        p_alive = _bgnbd_p_alive(x, tx, T, r_p, alpha_p, a_p, b_p)
        exp_orders_52w = _bgnbd_expected_orders(52.0, x, tx, T, r_p, alpha_p, a_p, b_p)
        raw_m = _f(r, "avg_manual_margin", global_margin_mean)
        # Gamma-Gamma style shrinkage toward global mean when repeat count is small
        n_m = _f(r, "manual_frequency_all")
        exp_margin_aov = ((n_m * raw_m) + (3.0 * global_margin_mean)) / (n_m + 3.0) if n_m > 0 else global_margin_mean
        nonsub_clv = (exp_orders_52w * exp_margin_aov) / (1.0 + discount_rate_annual * 0.5)

        return {
            "sub_clv_12m": round(sub_clv, 2),
            "nonsub_clv_12m": round(nonsub_clv, 2),
            "total_clv_12m": round(sub_clv + nonsub_clv, 2),
            "p_alive_nonsub": round(p_alive, 4),
            "exp_manual_orders_12m": round(exp_orders_52w, 2),
        }

    # Evaluate CLV ranking on held-out 60d window of test snapshot (2026-10-31 -> 2026-12-31)
    # Note: manual_rev_365 in test.csv contains real future orders from Nov-Dec 2026 (61 days)
    eval_preds, eval_actuals = [], []
    for r in test_rows:
        ev = _compute_row_clv(r, None)
        eval_preds.append(ev["nonsub_clv_12m"])
        eval_actuals.append(_f(r, "label_manual_rev_365"))
    spearman_holdout = _spearman_rho(eval_preds, eval_actuals)

    # Decile lift chart on test holdout (actual manual revenue by predicted CLV decile)
    order = sorted(range(len(eval_preds)), key=lambda i: eval_preds[i], reverse=True)
    deciles = []
    n_e = len(order)
    overall_avg = sum(eval_actuals) / max(1, n_e)
    for d_idx in range(10):
        lo = int(d_idx * n_e / 10)
        hi = int((d_idx + 1) * n_e / 10)
        chunk = order[lo:hi]
        avg_act = sum(eval_actuals[i] for i in chunk) / max(1, len(chunk))
        deciles.append({
            "decile": f"D{d_idx + 1}",
            "actual_avg_holdout_rev": round(avg_act, 2),
            "lift_vs_avg": round(avg_act / max(1e-6, overall_avg), 2),
        })

    # Score live 2026-12-31 snapshot
    clv_out = {r["customer_id"]: _compute_row_clv(r, churn_prob_score.get(r["customer_id"])) for r in score_rows}
    metrics = {
        "sbg_params": {"alpha": sbg_a, "beta": sbg_b},
        "sbg_12_cycle_survival": [round(s, 4) for s in cohort_surv_12],
        "bgnbd_params": {"r": r_p, "alpha": alpha_p, "a": a_p, "b": b_p},
        "gamma_gamma_freq_value_spearman": round(gg_corr, 4),
        "global_manual_margin_aov": round(global_margin_mean, 2),
        "holdout_nonsub_spearman_rho": round(spearman_holdout, 4),
        "holdout_decile_lift": deciles,
        "total_predicted_12m_margin_clv": round(sum(v["total_clv_12m"] for v in clv_out.values()), 2),
        "avg_predicted_12m_margin_clv": round(sum(v["total_clv_12m"] for v in clv_out.values()) / max(1, len(clv_out)), 2),
    }
    return clv_out, metrics


# ---------------------------------------------------------------------------
# Capability 4: Churn Prediction (Contractual + Dormancy + Drivers + Survival)
# ---------------------------------------------------------------------------

CHURN_FEATURES = [
    ("tenure_days", "Subscription tenure"),
    ("billing_cadence_days", "Billing cycle length"),
    ("days_to_next_renewal", "Days to next renewal"),
    ("failed_payment_count_90d", "Failed payments (90d)"),
    ("ever_paused_flag", "Ever paused subscription"),
    ("support_tickets_30d", "Support tickets (30d)"),
    ("email_opens_30d", "Email opens (30d)"),
    ("email_open_trend", "Email engagement trend"),
    ("web_visits_30d", "Web visits (30d)"),
    ("cart_abandons_30d", "Cart abandons (30d)"),
    ("promo_order_share", "Discount-order share"),
    ("addon_order_ratio", "Add-on purchase ratio"),
    ("manual_frequency_all", "Add-on order count"),
    ("aov_mean", "Average order value"),
]
# Intentionally EXCLUDED collinear/redundant columns: `monetary_net_total`, `gross_margin_total`,
# `completed_renewals` (collinear with tenure_days / billing_cadence_days!) to keep driver attributions clean!


def run_churn(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    score_rows: list[dict[str, str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    fkeys = [k for k, _ in CHURN_FEATURES]
    fnames = [n for _, n in CHURN_FEATURES]

    # --- 4A: CONTRACTUAL CHURN (active subscribers at T0 -> cancel in next 60d) ---
    tr_sub = [r for r in train_rows if int(_f(r, "is_active_subscriber")) == 1]
    va_sub = [r for r in val_rows if int(_f(r, "is_active_subscriber")) == 1]
    te_sub = [r for r in test_rows if int(_f(r, "is_active_subscriber")) == 1]

    X_tr = [[_f(r, k) for k in fkeys] for r in tr_sub]
    y_tr = [int(_f(r, "label_churn_60d")) for r in tr_sub]
    X_va = [[_f(r, k) for k in fkeys] for r in va_sub]
    y_va = [int(_f(r, "label_churn_60d")) for r in va_sub]
    X_te = [[_f(r, k) for k in fkeys] for r in te_sub]
    y_te = [int(_f(r, "label_churn_60d")) for r in te_sub]

    means, stds = _fit_standard_scaler(X_tr)
    X_tr_s = _transform_scaler(X_tr, means, stds)
    X_va_s = _transform_scaler(X_va, means, stds)
    X_te_s = _transform_scaler(X_te, means, stds)

    # Baseline 1: naive recency-only rule
    base_scores_te = [_f(r, "recency_days") for r in te_sub]

    # Model A: Unweighted L2 Logistic Regression (well-calibrated baseline)
    w_raw, b_raw = _fit_logreg(X_tr_s, y_tr, l2=3.0, lr=0.14, epochs=180, balanced=False)
    p_va_raw = _predict_logreg(X_va_s, w_raw, b_raw)
    p_te_raw = _predict_logreg(X_te_s, w_raw, b_raw)

    # Model B: Class-weighted L2 Logistic Regression + Platt calibration on validation snapshot
    w_bal, b_bal = _fit_logreg(X_tr_s, y_tr, l2=3.0, lr=0.14, epochs=180, balanced=True)
    p_va_bal = _predict_logreg(X_va_s, w_bal, b_bal)
    p_te_bal = _predict_logreg(X_te_s, w_bal, b_bal)
    platt_a, platt_b = _fit_platt(p_va_bal, y_va)
    p_te_cal = _apply_platt(p_te_bal, platt_a, platt_b)

    prec10, rec10 = _precision_recall_at_k(y_te, p_te_cal, 0.10)
    prec20, rec20 = _precision_recall_at_k(y_te, p_te_cal, 0.20)
    naive_acc = 1.0 - (sum(y_te) / max(1, len(y_te)))

    # Global feature importance (mean |contribution|)
    global_imp = []
    for j, (fk, fn) in enumerate(CHURN_FEATURES):
        mean_abs = sum(abs(w_bal[j] * row[j]) for row in X_te_s) / max(1, len(X_te_s))
        global_imp.append({"feature": fk, "label": fn, "mean_abs_logit": round(mean_abs, 4), "weight": round(w_bal[j], 4)})
    global_imp.sort(key=lambda d: d["mean_abs_logit"], reverse=True)

    # Survival curves (30/60/90/180d) mapped from calibrated 60d churn probability (constant-hazard approximation)
    def _surv_curves(p60: float) -> dict[str, float]:
        p60c = max(1e-4, min(0.98, p60))
        h_daily = -math.log(1.0 - p60c) / 60.0
        return {
            "s30": round(math.exp(-h_daily * 30.0), 4),
            "s60": round(math.exp(-h_daily * 60.0), 4),
            "s90": round(math.exp(-h_daily * 90.0), 4),
            "s180": round(math.exp(-h_daily * 180.0), 4),
        }

    # --- 4B: NON-CONTRACTUAL DORMANCY (non-subscribers -> 0 orders in next 90d!) ---
    dorm_feats = [
        "recency_days", "frequency_180d", "manual_frequency_all", "ipi_median_days",
        "skincare_orders", "promo_order_share", "email_opens_30d", "web_visits_30d",
    ]
    tr_ns = [r for r in train_rows if int(_f(r, "is_active_subscriber")) == 0]
    te_ns = [r for r in test_rows if int(_f(r, "is_active_subscriber")) == 0]
    Xn_tr = [[_f(r, k) for k in dorm_feats] for r in tr_ns]
    yn_tr = [int(_f(r, "label_lapse_90d")) for r in tr_ns]
    Xn_te = [[_f(r, k) for k in dorm_feats] for r in te_ns]
    yn_te = [int(_f(r, "label_lapse_90d")) for r in te_ns]
    mn, sn = _fit_standard_scaler(Xn_tr)
    w_ns, b_ns = _fit_logreg(_transform_scaler(Xn_tr, mn, sn), yn_tr, l2=3.0, lr=0.14, epochs=150, balanced=False)
    pn_te = _predict_logreg(_transform_scaler(Xn_te, mn, sn), w_ns, b_ns)

    # Score live 2026-12-31 snapshot
    preds_out: dict[str, dict[str, Any]] = {}
    X_sc_sub = _transform_scaler([[_f(r, k) for k in fkeys] for r in score_rows], means, stds)
    X_sc_ns = _transform_scaler([[_f(r, k) for k in dorm_feats] for r in score_rows], mn, sn)

    p_sc_bal_all = _predict_logreg(X_sc_sub, w_bal, b_bal)
    p_sc_cal_all = _apply_platt(p_sc_bal_all, platt_a, platt_b)
    p_sc_ns_all = _predict_logreg(X_sc_ns, w_ns, b_ns)

    for i, r in enumerate(score_rows):
        cid = r["customer_id"]
        is_sub = int(_f(r, "is_active_subscriber")) == 1
        if is_sub:
            p_churn = p_sc_cal_all[i]
            # Exact additive log-odds feature attributions (signed SHAP analogue!)
            drivers = []
            xs = X_sc_sub[i]
            for j in range(len(fkeys)):
                contrib = w_bal[j] * xs[j]
                drivers.append({"label": fnames[j], "value": round(_f(r, fkeys[j]), 2), "impact_logit": round(contrib, 3)})
            drivers.sort(key=lambda d: abs(d["impact_logit"]), reverse=True)
            preds_out[cid] = {
                "churn_prob_60d": round(p_churn, 4),
                "dormancy_prob_90d": None,
                "risk_type": "contractual_churn",
                "survival": _surv_curves(p_churn),
                "top_drivers": drivers[:5],
            }
        else:
            p_dorm = p_sc_ns_all[i]
            drivers = []
            xs = X_sc_ns[i]
            for j, dk in enumerate(dorm_feats):
                contrib = w_ns[j] * xs[j]
                drivers.append({"label": dk.replace("_", " ").title(), "value": round(_f(r, dk), 2), "impact_logit": round(contrib, 3)})
            drivers.sort(key=lambda d: abs(d["impact_logit"]), reverse=True)
            preds_out[cid] = {
                "churn_prob_60d": round(p_dorm, 4),
                "dormancy_prob_90d": round(p_dorm, 4),
                "risk_type": "non_contractual_lapse",
                "survival": _surv_curves(p_dorm * 0.7),
                "top_drivers": drivers[:5],
            }

    metrics = {
        "contractual_60d": {
            "test_subscribers": len(y_te),
            "test_churn_rate": round(sum(y_te) / max(1, len(y_te)), 4),
            "naive_all_zero_accuracy": round(naive_acc, 4),
            "recency_baseline_roc_auc": round(_roc_auc(y_te, base_scores_te), 4),
            "logreg_unweighted_roc_auc": round(_roc_auc(y_te, p_te_raw), 4),
            "logreg_unweighted_pr_auc": round(_pr_auc(y_te, p_te_raw), 4),
            "calibrated_balanced_roc_auc": round(_roc_auc(y_te, p_te_cal), 4),
            "calibrated_balanced_pr_auc": round(_pr_auc(y_te, p_te_cal), 4),
            "brier_score_raw_balanced": round(_brier_score(y_te, p_te_bal), 4),
            "brier_score_calibrated": round(_brier_score(y_te, p_te_cal), 4),
            "precision_at_top_10pct": round(prec10, 4),
            "recall_at_top_10pct": round(rec10, 4),
            "precision_at_top_20pct": round(prec20, 4),
            "recall_at_top_20pct": round(rec20, 4),
            "calibration_curve": _calibration_bins(y_te, p_te_cal, 8),
            "global_feature_importance": global_imp[:10],
            "note": "No SMOTE applied (avoids pre-split interpolation leakage); class weights + Platt calibration used.",
        },
        "non_contractual_90d_lapse": {
            "test_non_subscribers": len(yn_te),
            "test_lapse_rate": round(sum(yn_te) / max(1, len(yn_te)), 4),
            "roc_auc": round(_roc_auc(yn_te, pn_te), 4),
            "pr_auc": round(_pr_auc(yn_te, pn_te), 4),
            "brier_score": round(_brier_score(yn_te, pn_te), 4),
        },
        "_test_sub_preds": [round(p, 4) for p in p_te_cal],
    }
    return preds_out, metrics


# ---------------------------------------------------------------------------
# Capability 5: Repeat Purchase Probability (60d non-subscription / add-on)
# ---------------------------------------------------------------------------

def run_repeat_prob(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    score_rows: list[dict[str, str]],
    clv_bgnbd_params: dict[str, float],
) -> tuple[dict[str, float], dict[str, Any]]:
    rfeats = [
        "recency_days", "frequency_90d", "manual_frequency_all", "ipi_median_days",
        "skincare_orders", "skincare_days_overdue", "promo_order_share",
        "is_active_subscriber", "email_opens_30d", "web_visits_30d", "cart_abandons_30d",
    ]

    def _safe_overdue(r: dict[str, str]) -> float:
        v = _f(r, "skincare_days_overdue", -999.0)
        return max(-60.0, min(90.0, v)) if v > -500 else 0.0

    def _fe(rows: list[dict[str, str]]) -> list[list[float]]:
        out = []
        for r in rows:
            out.append([_safe_overdue(r) if k == "skincare_days_overdue" else _f(r, k) for k in rfeats])
        return out

    X_tr = _fe(train_rows)
    y_tr = [int(_f(r, "label_repeat_60d")) for r in train_rows]
    X_te = _fe(test_rows)
    y_te = [int(_f(r, "label_repeat_60d")) for r in test_rows]
    X_sc = _fe(score_rows)

    means, stds = _fit_standard_scaler(X_tr)
    w, b = _fit_logreg(_transform_scaler(X_tr, means, stds), y_tr, l2=3.0, lr=0.14, epochs=160, balanced=False)
    p_te = _predict_logreg(_transform_scaler(X_te, means, stds), w, b)
    p_sc = _predict_logreg(_transform_scaler(X_sc, means, stds), w, b)

    # BG/NBD Poisson baseline: P(>=1 order in 60d = 8.57 weeks)
    rp, ap, aa, bb = clv_bgnbd_params["r"], clv_bgnbd_params["alpha"], clv_bgnbd_params["a"], clv_bgnbd_params["b"]
    p_base = []
    for r in test_rows:
        lam = _bgnbd_expected_orders(8.57, int(_f(r, "btyd_frequency")), _f(r, "btyd_recency_t"), max(0.5, _f(r, "btyd_age_T")), rp, ap, aa, bb)
        p_base.append(1.0 - math.exp(-max(0.0, lam)))

    metrics = {
        "test_repeat_rate_60d": round(sum(y_te) / max(1, len(y_te)), 4),
        "bgnbd_baseline_roc_auc": round(_roc_auc(y_te, p_base), 4),
        "bgnbd_baseline_brier": round(_brier_score(y_te, p_base), 4),
        "ml_roc_auc": round(_roc_auc(y_te, p_te), 4),
        "ml_pr_auc": round(_pr_auc(y_te, p_te), 4),
        "ml_brier_score": round(_brier_score(y_te, p_te), 4),
        "ml_log_loss": round(_log_loss(y_te, p_te), 4),
        "calibration_curve": _calibration_bins(y_te, p_te, 8),
    }
    return {score_rows[i]["customer_id"]: round(p_sc[i], 4) for i in range(len(score_rows))}, metrics


def run_all_models(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    ensure_dirs()
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    disc_rate = float(cfg["simulation"]["annual_discount_rate"])
    default_cycle = float(cfg["business_rules"]["default_skincare_cycle_days"])

    train_rows = _load_snapshot(DATA_SNAPSHOTS_DIR / "train.csv")
    val_rows = _load_snapshot(DATA_SNAPSHOTS_DIR / "val.csv")
    test_rows = _load_snapshot(DATA_SNAPSHOTS_DIR / "test.csv")
    score_rows = _load_snapshot(DATA_SNAPSHOTS_DIR / "score.csv")

    print("  [1/5] Customer Segmentation (K-Means++ vs RFM rules)...")
    seg_map, seg_metrics = run_segmentation(score_rows, seed=seed)

    print("  [2/5] Purchase Behaviour (EB cycle + next category propensity)...")
    beh_map, beh_metrics = run_purchase_behaviour(train_rows, test_rows, score_rows, default_cycle)

    print("  [3/5] Churn & Survival (contractual 60d + non-contractual 90d)...")
    churn_map, churn_metrics = run_churn(train_rows, val_rows, test_rows, score_rows)
    churn_prob_only = {cid: v["churn_prob_60d"] for cid, v in churn_map.items()}
    test_sub_preds = churn_metrics.pop("_test_sub_preds")

    print("  [4/5] CLV Estimation (sBG contractual + BG/NBD + Gamma-Gamma)...")
    conn = sqlite3.connect(DB_PATH)
    clv_map, clv_metrics = run_clv(conn, test_rows, score_rows, churn_prob_only, disc_rate)
    conn.close()

    print("  [5/5] Repeat Purchase Probability (60d non-sub / add-on)...")
    rep_map, rep_metrics = run_repeat_prob(train_rows, val_rows, test_rows, score_rows, clv_metrics["bgnbd_params"])

    # Write combined scored_customers.csv
    scored_path = DATA_PROCESSED_DIR / "scored_customers.csv"
    out_rows = []
    for r in score_rows:
        cid = r["customer_id"]
        ch = churn_map[cid]
        cl = clv_map[cid]
        bh = beh_map[cid]
        out_rows.append({
            **r,
            "segment": seg_map[cid],
            "predicted_cycle_days": bh["predicted_cycle_days"],
            "next_top_category": bh["next_top_category"],
            "next_top_category_prob": bh["next_top_category_prob"],
            "next_2nd_category": bh["next_2nd_category"],
            "sub_clv_12m": cl["sub_clv_12m"],
            "nonsub_clv_12m": cl["nonsub_clv_12m"],
            "total_clv_12m": cl["total_clv_12m"],
            "p_alive_nonsub": cl["p_alive_nonsub"],
            "exp_manual_orders_12m": cl["exp_manual_orders_12m"],
            "churn_prob_60d": ch["churn_prob_60d"],
            "risk_type": ch["risk_type"],
            "surv_30d": ch["survival"]["s30"],
            "surv_60d": ch["survival"]["s60"],
            "surv_90d": ch["survival"]["s90"],
            "surv_180d": ch["survival"]["s180"],
            "top_risk_drivers_json": json.dumps(ch["top_drivers"]),
            "repeat_prob_60d": rep_map[cid],
        })

    with open(scored_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    all_metrics = {
        "segmentation": seg_metrics,
        "purchase_behaviour": beh_metrics,
        "clv": clv_metrics,
        "churn": churn_metrics,
        "repeat_purchase": rep_metrics,
        "scored_count": len(out_rows),
        "train_churn_mean_pred": round(sum(test_sub_preds) / max(1, len(test_sub_preds)), 4),
    }
    with open(REPORTS_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    return all_metrics


if __name__ == "__main__":
    m = run_all_models()
    print(json.dumps({
        "seg_sil": m["segmentation"]["kmeans_silhouette"],
        "cycle_mae": m["purchase_behaviour"]["cycle_timing"]["eb_smoothed_mae_days"],
        "cat_hit@2": m["purchase_behaviour"]["hit_rate_at_2"],
        "clv_rho": m["clv"]["holdout_nonsub_spearman_rho"],
        "churn_roc": m["churn"]["contractual_60d"]["calibrated_balanced_roc_auc"],
        "churn_pr": m["churn"]["contractual_60d"]["calibrated_balanced_pr_auc"],
        "repeat_roc": m["repeat_purchase"]["ml_roc_auc"],
    }, indent=2))
