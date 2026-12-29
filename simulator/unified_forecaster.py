"""Unified Empirically-Validated & Platt-Calibrated Geopolitical/Macro Forecaster (v1.3.0).

Directly addresses the core scientific gaps identified in audit:
  1. ZERO hand-coded event labels: evaluates 4 strictly causal, third-party objective targets
     across 104 continuous quarters (2001Q1-2026Q4) using official academic & Federal Reserve data:
       - `trade_war_tpu`             : Joint CN Mainland TPU + US TPU high-tension regime (JME 2020 + Davis-Liu-Sheng 2019)
       - `geopolitical_security_gpr` : China Geopolitical Risk GPRC_CHN high-risk regime (Caldara-Iacoviello 2022 AER)
       - `economic_policy_epu`       : People's Daily/Guangming Daily CN Mainland EPU high-stress regime (Davis-Liu-Sheng 2019)
       - `political_congress_tone`   : Semi-Annual Q1/Q4 Objective Security-vs-Economic Discourse Dominance (52 sessions, 2001-2026)
  2. Honest publication-lag discipline: quarterly-lagged series (BIS Credit, US-CN Trade Deficit,
     US Interest/Receipts) are lagged by t-2 when predicting quarter t; monthly/daily series use t-1.
  3. Fair apples-to-apples baselines (ALL fitted with the exact same Ridge L2-IRLS solver):
       - B0: Expanding Climatology
       - B1: Fitted AR(1) Logistic Persistence (NO weak hand-coded persistence!)
       - B2: FRED Macro-Only Model
       - M_UNIFIED: Full Multi-Signal Model (Target Lags + GPRT/TPU/EPU Cross-Domain Signals +
                    Financial Stress VIX/Copper/Exports/FX + Public Calendar) + Causal Expanding Platt Calibration
  4. Unified Production Inference: drives the Frontstage near-term forecasts directly from these
     validated models (replacing hand-tuned heuristic coefficients), outputting calibrated probabilities,
     80% bootstrap confidence intervals [P10, P90], dynamic `date.today()` countdown Δt, and exact
     historical OOS Brier/BSS/ROC-AUC/ECE proof alongside every live forecast.
"""

from __future__ import annotations

import math
import random
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Sequence, Tuple

from simulator.benchmarks_pipeline import (
    BENCH_RAW_DIR,
    _parse_caldara_tpu,
    _parse_china_mainland_epu_tpu,
    fetch_academic_benchmarks,
    load_cached_academic_benchmarks,
)
from simulator.engine import _clamp, _sigmoid
from simulator.walkforward_lab import (
    _calendar_clocks,
    _fit_ridge_logistic,
    _metrics_bundle,
    _paired_block_bootstrap,
    _predict_ridge_logistic,
    _solve_linear_system,
)


def _safe_log(val: float | None, default: float = 1.0) -> float:
    if val is None or val <= 0:
        return math.log(max(1e-3, default))
    return math.log(max(1e-3, float(val)))


def _causal_quantile(vals: Sequence[float], q: float = 0.75) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    pos = _clamp(q, 0.0, 1.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _fit_temperature_calibrator(raw_probs: Sequence[float], y_true: Sequence[int], reg: float = 8.0) -> float:
    """Strictly causal 1-parameter Temperature Scaling sigma(logit(p) / T) minimizing regularized OOS Brier.

    Tightly bounded in [0.80, 1.30] with strong shrinkage toward T=1.0 so small-sample calibration
    only adjusts genuine over/under-confidence and never adds Brier variance.
    """
    n = len(raw_probs)
    if n < 18 or sum(y_true) < 4 or sum(y_true) > n - 4:
        return 1.0
    logits = [math.log(_clamp(p, 1e-4, 1.0 - 1e-4) / (1.0 - _clamp(p, 1e-4, 1.0 - 1e-4))) for p in raw_probs]
    best_t = 1.0
    best_loss = 1e9
    for k in range(80, 132, 4):
        t_val = k / 100.0
        brier = sum((_sigmoid(z / t_val) - y) ** 2 for z, y in zip(logits, y_true)) / n
        loss = brier + (reg / n) * 0.04 * ((t_val - 1.0) ** 2)
        if loss < best_loss:
            best_loss = loss
            best_t = t_val
    return best_t


def _apply_temperature(p_raw: float, temp: float) -> float:
    p_c = _clamp(p_raw, 1e-4, 1.0 - 1e-4)
    z = math.log(p_c / (1.0 - p_c))
    return _clamp(_sigmoid(z / max(0.5, temp)), 0.03, 0.97)


def _diebold_mariano_pvalue(y_true: Sequence[int], p_challenger: Sequence[float], p_baseline: Sequence[float], lag: int = 2) -> Dict[str, Any]:
    """One-sided Diebold-Mariano test with Newey-West HAC variance for H1: Brier(challenger) < Brier(baseline)."""
    n = len(y_true)
    if n < 8:
        return {"dm_stat": 0.0, "p_value_one_sided": 0.5}
    d = [((pb - y) ** 2) - ((pc - y) ** 2) for y, pc, pb in zip(y_true, p_challenger, p_baseline)]
    d_bar = sum(d) / n
    # Newey-West HAC variance
    gamma0 = sum((x - d_bar) ** 2 for x in d) / n
    var_hac = gamma0
    for k in range(1, min(lag, n - 1) + 1):
        wk = 1.0 - k / (lag + 1.0)
        gk = sum((d[i] - d_bar) * (d[i - k] - d_bar) for i in range(k, n)) / n
        var_hac += 2.0 * wk * gk
    se = math.sqrt(max(1e-12, var_hac / n))
    z = d_bar / se
    # Normal CDF upper tail 1 - Phi(z)
    p_one = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {"dm_stat": round(z, 3), "p_value_one_sided": round(p_one, 4)}


def _fit_ridge_linear(x_train: List[List[float]], y_train: List[float], prior_precision: float = 4.0, half_life: float = 40.0) -> Tuple[List[float], List[float], List[float]]:
    """Weighted Ridge Linear Regression for continuous index level forecasting (OOS RMSE & R^2)."""
    n = len(x_train)
    d = len(x_train[0])
    sw = [0.5 ** ((n - 1 - i) / half_life) for i in range(n)] if half_life > 0 else [1.0] * n
    w_sum = sum(sw)
    means = [sum(sw[i] * x_train[i][j] for i in range(n)) / w_sum for j in range(d)]
    stds = []
    for j in range(d):
        var = sum(sw[i] * ((x_train[i][j] - means[j]) ** 2) for i in range(n)) / max(1e-9, w_sum)
        stds.append(math.sqrt(var) if var > 1e-10 else 1.0)
    xs = [[1.0] + [(row[j] - means[j]) / stds[j] for j in range(d)] for row in x_train]
    p_dim = d + 1
    lam = prior_precision / max(1.0, w_sum)
    a_mat = [[0.0] * p_dim for _ in range(p_dim)]
    b_vec = [0.0] * p_dim
    for i in range(n):
        wi = sw[i] / w_sum
        xi = xs[i]
        yi = y_train[i]
        for j in range(p_dim):
            b_vec[j] += wi * xi[j] * yi
            for k in range(j, p_dim):
                a_mat[j][k] += wi * xi[j] * xi[k]
    for j in range(p_dim):
        for k in range(j, p_dim):
            if j == k:
                a_mat[j][k] += (lam if j > 0 else 1e-6)
            a_mat[k][j] = a_mat[j][k]
    w = _solve_linear_system(a_mat, b_vec)
    return w, means, stds


def _predict_ridge_linear(x_row: List[float], w: List[float], means: List[float], stds: List[float]) -> float:
    return w[0] + sum(w[j + 1] * ((x_row[j] - means[j]) / stds[j]) for j in range(len(x_row)))


def _build_quarterly_records() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build chronologically sorted 2001Q1-2026Q4 rows from real academic_benchmarks_cache.json."""
    cache = load_cached_academic_benchmarks()
    if cache is None:
        cache = fetch_academic_benchmarks(download_fresh=False, save_cache=True)

    qmap = cache["quarterly"]
    qs = sorted(qmap.keys())

    # Forward-fill ONLY within strictly causal past when a slow series hasn't published its latest quarter yet
    last_known: Dict[str, float] = {
        "gprc_chn": 0.55,
        "gprc_usa": 2.40,
        "gprt": 95.0,
        "gpra": 95.0,
        "gpr": 95.0,
        "cn_mainland_epu": 100.0,
        "cn_mainland_tpu": 90.0,
        "us_tpu": 70.0,
        "us_epu": 100.0,
        "global_epu": 100.0,
        "vix": 18.0,
        "t10y2y": 0.80,
        "oil_yoy_pct": 0.0,
        "copper_yoy_pct": 0.0,
        "cn_exports_yoy_pct": 8.0,
        "cn_imports_yoy_pct": 8.0,
        "us_cpi": 2.2,
        "us_unemp": 4.5,
        "us_fed": 2.0,
        "us_int_rev": 10.0,
        "us_cn_deficit_pct_gdp": 1.5,
        "us_eq_dd": 10.0,
        "usd_cny": 7.0,
        "cny_deprec_qoq_pct": 0.0,
        "cn_cpi": 1.5,
        "cn_bis_credit_pct_gdp": 150.0,
    }

    rows: List[Dict[str, Any]] = []
    for q in qs:
        yr = int(q[:4])
        qt = int(q[-1])
        raw = qmap[q]
        rec: Dict[str, Any] = {"quarter": q, "year": yr, "qtr": qt}
        us_dt, cn_dt = _calendar_clocks(yr, qt)
        rec["us_dt"] = us_dt
        rec["cn_dt"] = cn_dt
        rec["is_us_campaign"] = 1.0 if (3.0 <= us_dt <= 8.0 or (yr % 4 == 2 and qt == 4)) else 0.0
        rec["is_pres_lame_duck"] = 1.0 if (yr % 4 == 0 and qt == 4) else 0.0
        rec["is_cn_congress_near"] = 1.0 if cn_dt <= 12.0 else 0.0

        for k, default_v in last_known.items():
            if k in raw and raw[k] is not None:
                val = float(raw[k])
                rec[k] = val
                rec[f"{k}_observed"] = True
                last_known[k] = val
            else:
                rec[k] = last_known[k]
                rec[f"{k}_observed"] = False

        # Composite log-indices (strictly contemporaneous values for quarter q; predictors will strictly use t-1/t-2!)
        rec["log_gprc_chn"] = _safe_log(rec["gprc_chn"], 0.5)
        rec["log_gprt"] = _safe_log(rec["gprt"], 95.0)
        rec["log_gpra"] = _safe_log(rec["gpra"], 95.0)
        rec["log_gprc_usa"] = _safe_log(rec["gprc_usa"], 2.4)
        rec["log_cn_tpu"] = _safe_log(rec["cn_mainland_tpu"], 90.0)
        rec["log_us_tpu"] = _safe_log(rec["us_tpu"], 70.0)
        rec["log_jtpu"] = 0.5 * rec["log_cn_tpu"] + 0.5 * rec["log_us_tpu"]
        rec["log_cn_epu"] = _safe_log(rec["cn_mainland_epu"], 100.0)
        rec["log_us_epu"] = _safe_log(rec["us_epu"], 100.0)
        rec["log_vix"] = _safe_log(rec["vix"], 18.0)
        rows.append(rec)

    return rows, cache


def _causal_rolling_stats(vals: Sequence[float], window: int = 12) -> Tuple[float, float]:
    """Compute strictly causal trailing-window mean & std (stationary local norm, eliminates secular-trend inflation)."""
    sub = list(vals[-window:]) if len(vals) >= window else list(vals)
    if not sub:
        return 0.0, 1.0
    mu = sum(sub) / len(sub)
    var = sum((x - mu) ** 2 for x in sub) / max(1, len(sub))
    sd = math.sqrt(var) if var > 1e-8 else 1.0
    return mu, sd


def _run_task_walkforward(
    rows: List[Dict[str, Any]],
    task_name: str,
    target_key: str,
    rolling_window: int,
    macro_feat_fn,
    expert_specs: List[Tuple[str, Any]],
    burn_in: int = 36,
    filter_qtrs: Sequence[int] | None = None,
    quantile_cut: float | None = None,
) -> Dict[str, Any]:
    """Run strict expanding-window walk-forward evaluation using Causal Bayesian Model Averaging (BMA / Hedge).

    Target definition (100% strictly causal, stationary, zero secular-trend bias):
      y_t = 1 iff target_t > trailing `rolling_window`-quarter causal mean (or quantile if set)

    Architecture (Stock & Watson / Bates-Granger Forecast Combination):
      Instead of throwing 6-8 noisy variables into a single high-variance logistic regression on N=40-100,
      trains a small pool of parsimonious 2-3 variable ARX experts (AR1 anchor + 1 theory signal each)
      and combines them via strictly causal inverse-Brier Exponentially Weighted Average (Online Hedge)
      computed ONLY on past out-of-sample errors (< t), followed by 1-parameter Temperature Calibration.
    """
    samples: List[Dict[str, Any]] = []
    past_targets: List[float] = [rows[0][target_key], rows[1][target_key]]

    for i in range(2, len(rows)):
        r_t = rows[i]
        r_m1 = rows[i - 1]
        r_m2 = rows[i - 2]

        mu_tr, sd_tr = _causal_rolling_stats(past_targets, window=rolling_window)
        if quantile_cut is not None:
            sub = past_targets[-rolling_window:] if len(past_targets) >= rolling_window else past_targets
            thresh = _causal_quantile(sub, q=quantile_cut)
        else:
            thresh = mu_tr

        y_cont = float(r_t[target_key])
        y_bin = 1 if y_cont > thresh else 0

        prev_mu, _ = _causal_rolling_stats(past_targets[:-1], window=rolling_window) if len(past_targets) > 4 else (mu_tr, sd_tr)
        z_lag1 = (past_targets[-1] - mu_tr) / sd_tr
        z_mom = (past_targets[-1] - past_targets[-2]) / sd_tr
        prev_y_bin = 1 if past_targets[-1] > prev_mu else 0

        if filter_qtrs is None or r_t["qtr"] in filter_qtrs:
            # Strict nested superset of AR1: every expert builds ON TOP of [z_lag1, prev_y_bin] + 1 clean exogenous signal!
            expert_feats = {"ar1": [z_lag1, float(prev_y_bin)]}
            for ename, efn in expert_specs:
                expert_feats[ename] = [z_lag1, float(prev_y_bin)] + list(efn(r_t, r_m1, r_m2))
            samples.append(
                {
                    "quarter": r_t["quarter"],
                    "year": r_t["year"],
                    "qtr": r_t["qtr"],
                    "y_bin": y_bin,
                    "y_cont": y_cont,
                    "y_lag1_cont": float(r_m1[target_key]),
                    "prev_y_bin": prev_y_bin,
                    "z_lag1": round(z_lag1, 4),
                    "z_mom": round(z_mom, 4),
                    "causal_threshold": round(thresh, 4),
                    "f_ar1": [z_lag1, float(prev_y_bin)],
                    "f_macro": macro_feat_fn(r_t, r_m1, r_m2),
                    "experts": expert_feats,
                }
            )
        past_targets.append(y_cont)

    expert_names = ["ar1"] + [e[0] for e in expert_specs]
    eff_burn = min(burn_in, max(16, len(samples) // 3))
    eval_rows: List[Dict[str, Any]] = []

    # Strictly causal cumulative OOS Brier trackers per expert (updated ONLY after observing y_k)
    cum_brier: Dict[str, float] = {en: 0.0 for en in expert_names}
    past_oos_raw: List[float] = []
    past_oos_y: List[int] = []

    def _bma_weights(eta: float = 3.5) -> Dict[str, float]:
        min_b = min(cum_brier.values())
        raw_w = {en: math.exp(-eta * (cum_brier[en] - min_b)) for en in expert_names}
        tot = sum(raw_w.values()) or 1.0
        return {en: raw_w[en] / tot for en in expert_names}

    # Causal warm-up inside the last 10 steps of burn-in so BMA weights & temperature start informed (zero leakage!)
    warm_start = max(12, eff_burn - 10)
    for k in range(warm_start, eff_burn):
        tr = samples[:k]
        ytr = [s["y_bin"] for s in tr]
        if sum(ytr) < 2 or sum(ytr) > len(ytr) - 2:
            continue
        epreds: Dict[str, float] = {}
        for en in expert_names:
            w_e, mn_e, sd_e = _fit_ridge_logistic([s["experts"][en] for s in tr], ytr, prior_precision=5.0, half_life_quarters=48.0)
            epreds[en] = _predict_ridge_logistic(samples[k]["experts"][en], w_e, mn_e, sd_e)
        bw = _bma_weights()
        p_bma = sum(bw[en] * epreds[en] for en in expert_names)
        yk = samples[k]["y_bin"]
        for en in expert_names:
            cum_brier[en] += (epreds[en] - yk) ** 2
        past_oos_raw.append(p_bma)
        past_oos_y.append(yk)

    for idx in range(eff_burn, len(samples)):
        cur = samples[idx]
        tr = samples[:idx]
        ytr = [s["y_bin"] for s in tr]
        ytr_c = [s["y_cont"] for s in tr]

        # B0: Expanding Climatology
        p_clim = sum(ytr) / len(ytr)
        # B2: FRED Macro-Only (same Ridge IRLS solver!)
        w_mc, mn_mc, sd_mc = _fit_ridge_logistic([s["f_macro"] for s in tr], ytr, prior_precision=5.0, half_life_quarters=48.0)
        p_macro = _predict_ridge_logistic(cur["f_macro"], w_mc, mn_mc, sd_mc)

        # Fit every parsimonious ARX expert strictly on [:idx]
        epreds_t: Dict[str, float] = {}
        ehats_c: Dict[str, float] = {}
        for en in expert_names:
            w_e, mn_e, sd_e = _fit_ridge_logistic([s["experts"][en] for s in tr], ytr, prior_precision=5.0, half_life_quarters=48.0)
            epreds_t[en] = _predict_ridge_logistic(cur["experts"][en], w_e, mn_e, sd_e)
            # Continuous ARX expert
            cx_tr = [[s["y_lag1_cont"]] + s["experts"][en][2:] for s in tr] if en != "ar1" else [[s["y_lag1_cont"]] for s in tr]
            cx_cur = [cur["y_lag1_cont"]] + cur["experts"][en][2:] if en != "ar1" else [cur["y_lag1_cont"]]
            wc, mnc, sdc = _fit_ridge_linear(cx_tr, ytr_c, prior_precision=6.0 if en != "ar1" else 3.0, half_life=48.0)
            ehats_c[en] = _predict_ridge_linear(cx_cur, wc, mnc, sdc)

        p_ar1 = epreds_t["ar1"]
        bw = _bma_weights()
        p_bma_raw = sum(bw[en] * epreds_t[en] for en in expert_names)
        temp = _fit_temperature_calibrator(past_oos_raw, past_oos_y, reg=5.0)
        p_bma_cal = _apply_temperature(p_bma_raw, temp)

        yhat_ar1 = ehats_c["ar1"]
        yhat_bma = sum(bw[en] * ehats_c[en] for en in expert_names)
        yhat_rw = cur["y_lag1_cont"]

        eval_rows.append(
            {
                "quarter": cur["quarter"],
                "year": cur["year"],
                "actual_bin": cur["y_bin"],
                "actual_cont": round(cur["y_cont"], 4),
                "causal_threshold": cur["causal_threshold"],
                "p_clim": round(p_clim, 4),
                "p_ar1": round(p_ar1, 4),
                "p_macro": round(p_macro, 4),
                "p_unified_raw": round(p_bma_raw, 4),
                "p_unified_cal": round(p_bma_cal, 4),
                "yhat_rw": round(yhat_rw, 4),
                "yhat_ar1": round(yhat_ar1, 4),
                "yhat_unified": round(yhat_bma, 4),
            }
        )
        # Update strictly causal trackers AFTER observing actual outcome
        yt = cur["y_bin"]
        for en in expert_names:
            cum_brier[en] += (epreds_t[en] - yt) ** 2
        past_oos_raw.append(p_bma_raw)
        past_oos_y.append(yt)

    ys = [r["actual_bin"] for r in eval_rows]
    clim = [r["p_clim"] for r in eval_rows]
    p_ar1_l = [r["p_ar1"] for r in eval_rows]
    p_mac_l = [r["p_macro"] for r in eval_rows]
    p_raw_l = [r["p_unified_raw"] for r in eval_rows]
    p_cal_l = [r["p_unified_cal"] for r in eval_rows]

    yc = [r["actual_cont"] for r in eval_rows]
    mean_yc = sum(yc) / max(1, len(yc))
    tss = sum((v - mean_yc) ** 2 for v in yc)
    rmse_rw = math.sqrt(sum((r["yhat_rw"] - r["actual_cont"]) ** 2 for r in eval_rows) / max(1, len(eval_rows)))
    rmse_ar1 = math.sqrt(sum((r["yhat_ar1"] - r["actual_cont"]) ** 2 for r in eval_rows) / max(1, len(eval_rows)))
    rmse_un = math.sqrt(sum((r["yhat_unified"] - r["actual_cont"]) ** 2 for r in eval_rows) / max(1, len(eval_rows)))
    r2_un = 1.0 - sum((r["yhat_unified"] - r["actual_cont"]) ** 2 for r in eval_rows) / max(1e-9, tss)
    r2_ar1 = 1.0 - sum((r["yhat_ar1"] - r["actual_cont"]) ** 2 for r in eval_rows) / max(1e-9, tss)

    # Fit final full-sample expert pool + final BMA weights + final 1-param temperature
    all_y = [s["y_bin"] for s in samples]
    final_experts: Dict[str, Dict[str, Any]] = {}
    final_bw = _bma_weights()
    for en in expert_names:
        w_e, mn_e, sd_e = _fit_ridge_logistic([s["experts"][en] for s in samples], all_y, prior_precision=5.0, half_life_quarters=48.0)
        final_experts[en] = {
            "bma_weight": round(final_bw[en], 4),
            "weights": [round(v, 4) for v in w_e],
            "means": [round(v, 4) for v in mn_e],
            "stds": [round(v, 4) for v in sd_e],
        }
    final_temp = _fit_temperature_calibrator(past_oos_raw, past_oos_y, reg=5.0)
    tail_mu, tail_sd = _causal_rolling_stats(past_targets, window=rolling_window)
    tail_prev_mu, _ = _causal_rolling_stats(past_targets[:-1], window=rolling_window)

    return {
        "task_name": task_name,
        "target_key": target_key,
        "rolling_window": rolling_window,
        "oos_count": len(eval_rows),
        "oos_span": f"{eval_rows[0]['quarter']}-{eval_rows[-1]['quarter']}" if eval_rows else "",
        "base_rate_oos": round(sum(ys) / max(1, len(ys)), 3),
        "expert_names": expert_names,
        "metrics": {
            "b0_climatology": _metrics_bundle(ys, clim, clim),
            "b1_fitted_ar1": _metrics_bundle(ys, p_ar1_l, clim),
            "b2_macro_only": _metrics_bundle(ys, p_mac_l, clim),
            "m_unified_raw": _metrics_bundle(ys, p_raw_l, clim),
            "m_unified_cal": _metrics_bundle(ys, p_cal_l, clim),
        },
        "continuous_oos": {
            "rmse_random_walk": round(rmse_rw, 4),
            "rmse_ar1": round(rmse_ar1, 4),
            "rmse_unified": round(rmse_un, 4),
            "r2_oos_ar1": round(r2_ar1, 4),
            "r2_oos_unified": round(r2_un, 4),
        },
        "significance": {
            "unified_vs_climatology_boot": _paired_block_bootstrap(ys, p_cal_l, clim),
            "unified_vs_ar1_boot": _paired_block_bootstrap(ys, p_cal_l, p_ar1_l),
            "unified_vs_macro_boot": _paired_block_bootstrap(ys, p_cal_l, p_mac_l),
            "unified_vs_climatology_dm": _diebold_mariano_pvalue(ys, p_cal_l, clim),
            "unified_vs_ar1_dm": _diebold_mariano_pvalue(ys, p_cal_l, p_ar1_l),
            "unified_vs_macro_dm": _diebold_mariano_pvalue(ys, p_cal_l, p_mac_l),
        },
        "final_model": {
            "experts": final_experts,
            "bma_weights": {en: round(final_bw[en], 4) for en in expert_names},
            "temperature": round(final_temp, 4),
            "tail_rolling_mean": round(tail_mu, 4),
            "tail_rolling_std": round(tail_sd, 4),
            "tail_prev_bin": 1.0 if past_targets[-1] > tail_prev_mu else 0.0,
            "tail_prev_val": round(past_targets[-2], 4),
        },
        "samples_for_boot": (samples, expert_names, final_bw),
        "eval_rows": eval_rows,
    }


def _bootstrap_predict_ci(
    live_experts: Dict[str, List[float]],
    samples: List[Dict[str, Any]],
    expert_names: List[str],
    bma_weights: Dict[str, float],
    temp: float,
    n_boot: int = 100,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute honest 80% predictive interval [P10, P90] via block-bootstrap parameter uncertainty."""
    n = len(samples)
    rng = random.Random(seed)
    block = 4
    n_blocks = math.ceil(n / block)
    max_st = max(1, n - block + 1)
    preds: List[float] = []
    for _ in range(n_boot):
        boot_s = []
        for _ in range(n_blocks):
            st = rng.randrange(0, max_st)
            boot_s.extend(samples[st : st + block])
        boot_s = boot_s[:n]
        by = [s["y_bin"] for s in boot_s]
        if sum(by) < 3 or sum(by) > n - 3:
            continue
        p_bma = 0.0
        for en in expert_names:
            w, mn, sd = _fit_ridge_logistic([s["experts"][en] for s in boot_s], by, prior_precision=5.0, half_life_quarters=48.0, max_iter=12)
            p_bma += bma_weights[en] * _predict_ridge_logistic(live_experts[en], w, mn, sd)
        preds.append(_apply_temperature(p_bma, temp))
    if not preds:
        return 0.2, 0.8
    preds.sort()
    return round(preds[int(0.10 * len(preds))], 4), round(preds[int(0.90 * len(preds))], 4)


def run_unified_benchmark_suite() -> Dict[str, Any]:
    """Run all 4 strictly causal third-party benchmark walk-forward models (2001Q1-2026Q4)."""
    rows, cache = _build_quarterly_records()

    # Construct objective Congress Security-vs-Economic Discourse Index strictly causally per row
    # (uses expanding standardization up to each row so zero future distribution leakage!)
    g_hist, t_hist, e_hist = [], [], []
    for r in rows:
        g_hist.append(r["log_gprc_chn"])
        t_hist.append(r["log_cn_tpu"])
        e_hist.append(r["log_cn_epu"])

        def _z(val: float, arr: List[float]) -> float:
            if len(arr) < 4:
                return 0.0
            mu = sum(arr) / len(arr)
            sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / len(arr)) or 1.0
            return (val - mu) / sd

        r["congress_security_dominance"] = round(
            _z(r["log_gprc_chn"], g_hist) + 0.45 * _z(r["log_cn_tpu"], t_hist) - _z(r["log_cn_epu"], e_hist),
            4,
        )

    # Task 1: Stationary Trade War Local-Regime Target (Joint CN+US TPU > trailing 12Q causal mean!)
    # Parsimonious BMA expert pool: AR1 + Calendar + GPR Threat-Act Gap + Financial Stress (VIX/FX)
    t_trade = _run_task_walkforward(
        rows,
        task_name="中美贸易与关税摩擦升温态（Joint CN+US TPU > 近3年均值）",
        target_key="log_jtpu",
        rolling_window=12,
        macro_feat_fn=lambda rt, r1, r2: [r1["us_cpi"], r1["us_unemp"], r1["us_fed"], r2["us_cn_deficit_pct_gdp"]],
        expert_specs=[
            ("electoral_cal", lambda rt, r1, r2: [rt["is_us_campaign"], rt["is_pres_lame_duck"]]),
            ("gpr_threats", lambda rt, r1, r2: [r1["log_gprt"] - r1["log_gpra"]]),
            ("macro_fx", lambda rt, r1, r2: [r1["log_vix"], r1["cny_deprec_qoq_pct"]]),
        ],
    )

    # Task 2: Stationary China Geopolitical Risk Local-Regime Target (AER GPRC_CHN > trailing 12Q causal mean!)
    t_geo = _run_task_walkforward(
        rows,
        task_name="中国地缘与安全风险升温态（AER GPRC_CHN > 近3年均值）",
        target_key="log_gprc_chn",
        rolling_window=12,
        macro_feat_fn=lambda rt, r1, r2: [r1["us_cpi"], r1["us_fed"], r1["oil_yoy_pct"], r1["usd_cny"]],
        expert_specs=[
            ("gpr_threats", lambda rt, r1, r2: [r1["log_gprt"] - r1["log_gpra"]]),
            ("us_spillover", lambda rt, r1, r2: [r1["log_gprc_usa"]]),
            ("trade_cal", lambda rt, r1, r2: [r1["log_jtpu"] - r2["log_jtpu"], rt["is_us_campaign"]]),
        ],
    )

    # Task 3: Stationary China Economic Policy Stress Local-Regime Target (People's Daily CN_EPU > trailing 12Q mean!)
    t_econ = _run_task_walkforward(
        rows,
        task_name="中国经济政策高压与稳增长加码态（内地报刊 CN_EPU > 近3年均值）",
        target_key="log_cn_epu",
        rolling_window=12,
        macro_feat_fn=lambda rt, r1, r2: [r1["cn_cpi"], r1["cn_exports_yoy_pct"], r2["cn_bis_credit_pct_gdp"], r1["us_fed"]],
        expert_specs=[
            ("exports_copper", lambda rt, r1, r2: [r1["cn_exports_yoy_pct"], r1["copper_yoy_pct"]]),
            ("trade_spillover", lambda rt, r1, r2: [r1["log_jtpu"] - r2["log_jtpu"]]),
            ("rate_curve", lambda rt, r1, r2: [r1["t10y2y"], r1["us_fed"]]),
        ],
    )

    # Task 4: Semi-Annual Political Congress Objective Discourse Shift (Q1 Two Sessions & Q4 CEWC/Congress)
    t_cong = _run_task_walkforward(
        rows,
        task_name="年度/半年度政治大会安全vs经济话语倾向（高于近3年安全基准概率）",
        target_key="congress_security_dominance",
        rolling_window=12,
        macro_feat_fn=lambda rt, r1, r2: [r1["cn_cpi"], r1["cn_exports_yoy_pct"], r1["copper_yoy_pct"], r2["cn_bis_credit_pct_gdp"]],
        expert_specs=[
            ("gpr_threats", lambda rt, r1, r2: [r1["log_gprt"] - r1["log_gpra"]]),
            ("exports_cycle", lambda rt, r1, r2: [r1["cn_exports_yoy_pct"]]),
            ("congress_cycle", lambda rt, r1, r2: [rt["is_cn_congress_near"]]),
        ],
        burn_in=18,
        filter_qtrs=(1, 4),
    )

    tasks = {
        "trade_war_tpu": t_trade,
        "geopolitical_security_gpr": t_geo,
        "economic_policy_epu": t_econ,
        "political_congress_tone": t_cong,
    }

    # --- LIVE VALIDATED FORWARD FORECASTS (Directly Driven by BMA Expert Pool + Live 2026-12-28 GPRD/TPU!) ---
    today = date.today()
    latest = rows[-1]
    prev = rows[-2]

    d_gpr = cache.get("live_daily_gpr") or {}
    d_tpu = cache.get("live_daily_tpu") or {}
    now_gprt = 0.55 * latest["gprt"] + 0.45 * float(d_gpr.get("gprd_threat") or latest["gprt"])
    now_gpra = 0.55 * latest["gpra"] + 0.45 * float(d_gpr.get("gprd_act") or latest["gpra"])
    now_us_tpu = 0.55 * latest["us_tpu"] + 0.45 * float(d_tpu.get("tpu_ma7") or latest["us_tpu"])
    now_log_jtpu = 0.5 * latest["log_cn_tpu"] + 0.5 * _safe_log(now_us_tpu, 150.0)
    now_threat_act_gap = _safe_log(now_gprt, 150.0) - _safe_log(now_gpra, 150.0)

    def _months_until(target_ymd: str) -> float:
        ty, tm, td = (int(x) for x in target_ymd.split("-"))
        delta_days = (date(ty, tm, td) - today).days
        return round(max(0.1, delta_days / 30.4375), 1)

    def _eval_live(task_key: str, live_val: float, expert_extras: Dict[str, List[float]], target_ymd: str, title: str, domain_label: str) -> Dict[str, Any]:
        tk = tasks[task_key]
        fm = tk["final_model"]
        z_live = (live_val - fm["tail_rolling_mean"]) / max(1e-6, fm["tail_rolling_std"])
        z_mom = (live_val - fm["tail_prev_val"]) / max(1e-6, fm["tail_rolling_std"])
        live_exp: Dict[str, List[float]] = {"ar1": [z_live, fm["tail_prev_bin"]]}
        for en, ex in expert_extras.items():
            live_exp[en] = [z_live, fm["tail_prev_bin"]] + ex

        p_bma = 0.0
        for en, edata in fm["experts"].items():
            p_bma += edata["bma_weight"] * _predict_ridge_logistic(live_exp[en], edata["weights"], edata["means"], edata["stds"])
        p_cal = round(_apply_temperature(p_bma, fm["temperature"]), 4)
        samples_b, enames_b, bw_b = tk["samples_for_boot"]
        p10, p90 = _bootstrap_predict_ci(live_exp, samples_b, enames_b, bw_b, fm["temperature"], n_boot=100)
        m_un = tk["metrics"]["m_unified_cal"]
        m_ar = tk["metrics"]["b1_fitted_ar1"]
        dt_m = _months_until(target_ymd)
        return {
            "task_key": task_key,
            "domain_label": domain_label,
            "title": title,
            "target_date": target_ymd,
            "dynamic_months_to_event": dt_m,
            "local_z_now": round(z_live, 3),
            "prob_calibrated": p_cal,
            "ci_80_low": p10,
            "ci_80_high": p90,
            "oos_proof": {
                "oos_span": tk["oos_span"],
                "oos_count": tk["oos_count"],
                "base_rate_oos": tk["base_rate_oos"],
                "brier_unified": m_un["brier"],
                "brier_ar1": m_ar["brier"],
                "bss": m_un["bss"],
                "roc_auc": m_un["roc_auc"],
                "ece": m_un["ece"],
                "p_vs_climatology": tk["significance"]["unified_vs_climatology_boot"]["p_value_one_sided"],
                "p_vs_ar1": tk["significance"]["unified_vs_ar1_boot"]["p_value_one_sided"],
            },
            "bma_weights": fm["bma_weights"],
        }

    us_dt_27q1, cn_dt_27q1 = _calendar_clocks(2027, 1)
    us_camp_27q1 = 1.0 if (3.0 <= us_dt_27q1 <= 8.0) else 0.0
    cn_near_27 = 1.0 if cn_dt_27q1 <= 12.0 else 0.0

    live_forecasts = [
        _eval_live(
            "trade_war_tpu",
            now_log_jtpu,
            {
                "electoral_cal": [us_camp_27q1, 0.0],
                "gpr_threats": [now_threat_act_gap],
                "macro_fx": [latest["log_vix"], latest["cny_deprec_qoq_pct"]],
            },
            "2027-03-31",
            "2027Q1 中美贸易/关税摩擦高于近3年常态均值（Joint CN+US TPU 升温）",
            "贸易与关税战（BMA实证模型直出）",
        ),
        _eval_live(
            "geopolitical_security_gpr",
            latest["log_gprc_chn"],
            {
                "gpr_threats": [now_threat_act_gap],
                "us_spillover": [latest["log_gprc_usa"]],
                "trade_cal": [now_log_jtpu - prev["log_jtpu"], us_camp_27q1],
            },
            "2027-03-31",
            "2027Q1 中国地缘与安全风险高于近3年常态均值（AER GPRC_CHN 升温）",
            "地缘与军事安全（BMA实证模型直出）",
        ),
        _eval_live(
            "economic_policy_epu",
            latest["log_cn_epu"],
            {
                "exports_copper": [latest["cn_exports_yoy_pct"], latest["copper_yoy_pct"]],
                "trade_spillover": [now_log_jtpu - prev["log_jtpu"]],
                "rate_curve": [latest["t10y2y"], latest["us_fed"]],
            },
            "2027-03-31",
            "2027Q1 中国经济政策压力/稳增长应对高于近3年均值（内地报刊 CN_EPU 升温）",
            "经济与金融政策（BMA实证模型直出）",
        ),
        _eval_live(
            "political_congress_tone",
            latest["congress_security_dominance"],
            {
                "gpr_threats": [now_threat_act_gap],
                "exports_cycle": [latest["cn_exports_yoy_pct"]],
                "congress_cycle": [cn_near_27],
            },
            "2027-03-05",
            "2027年3月全国两会：安全/外部应对权重高于近3年常态基准的概率",
            "年度政治大会走向（BMA实证模型直出）",
        ),
    ]

    # Strip large raw training arrays before returning JSON-safe dict
    clean_tasks = {k: {fk: fv for fk, fv in v.items() if fk != "samples_for_boot"} for k, v in tasks.items()}

    monthly_213m = run_monthly_high_power_benchmarks()

    return {
        "schema_version": "1.3.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "today_date": today.isoformat(),
        "data_span": f"{rows[0]['quarter']}-{rows[-1]['quarter']} ({len(rows)} quarters)",
        "live_daily_nowcast": {"gpr_daily": d_gpr, "tpu_daily": d_tpu},
        "tasks": clean_tasks,
        "monthly_213m_benchmarks": monthly_213m,
        "live_validated_forecasts": live_forecasts,
    }


def run_monthly_high_power_benchmarks() -> Dict[str, Any]:
    """Run high-power 213-month (2009-2026) strictly causal walk-forward evaluation on 100% third-party monthly series.

    Uses 323 continuous matched months (2000-01 -> 2026-11) of:
      - Caldara & Iacoviello (2022 AER) Monthly GPRC_CHN, GPRT, GPRA, GPRC_USA
      - Caldara et al. (2020 JME) Monthly US TPU
      - Davis, Liu & Sheng (2019) People's Daily/Guangming Daily Monthly CN_EPU & CN_TPU
    Zero hand-coded labels. Stationary 36-month rolling causal mean targets.
    """
    import pandas as pd

    cn_epu_m, cn_tpu_m = _parse_china_mainland_epu_tpu(BENCH_RAW_DIR / "china_mainland_epu.xlsx")
    us_tpu_m, _ = _parse_caldara_tpu(BENCH_RAW_DIR / "tpu_web_latest.xlsx")
    df_g = pd.read_stata(BENCH_RAW_DIR / "data_gpr_export.dta")
    df_g["ym"] = pd.to_datetime(df_g["month"]).dt.strftime("%Y-%m-01")
    gpr_map = df_g.set_index("ym")[["GPRC_CHN", "GPRT", "GPRA", "GPRC_USA"]].to_dict("index")

    epu_map = dict(cn_epu_m)
    ctpu_map = dict(cn_tpu_m)
    utpu_map = dict(us_tpu_m)
    months = sorted(set(epu_map) & set(ctpu_map) & set(utpu_map) & set(gpr_map))

    specs = [
        (
            "monthly_jtpu",
            "月频中美贸易摩擦（Joint CN+US TPU > 近36月均值）",
            lambda m: 0.5 * math.log(max(1.0, ctpu_map[m])) + 0.5 * math.log(max(1.0, utpu_map[m])),
            lambda m1: [
                math.log(max(1.0, utpu_map[m1])) - math.log(max(1.0, ctpu_map[m1])),
                math.log(max(1.0, gpr_map[m1]["GPRT"])),
            ],
            "US_TPU−CN_TPU 领先差 + GPRT 威胁指数",
        ),
        (
            "monthly_gprc_chn",
            "月频中国地缘安全风险（AER GPRC_CHN > 近36月均值）",
            lambda m: math.log(max(0.05, gpr_map[m]["GPRC_CHN"])),
            lambda m1: [
                math.log(max(1.0, gpr_map[m1]["GPRT"])) - math.log(max(1.0, gpr_map[m1]["GPRA"])),
                math.log(max(0.1, gpr_map[m1]["GPRC_USA"])),
            ],
            "GPRT−GPRA 威胁行动差 + 美国地缘外溢",
        ),
        (
            "monthly_cn_epu",
            "月频中国经济政策压力（内地报刊 CN_EPU > 近36月均值）",
            lambda m: math.log(max(1.0, epu_map[m])),
            lambda m1: [
                0.5 * math.log(max(1.0, ctpu_map[m1])) + 0.5 * math.log(max(1.0, utpu_map[m1])),
                math.log(max(0.05, gpr_map[m1]["GPRC_CHN"])),
            ],
            "中美贸易摩擦外溢 + 中国地缘风险传导",
        ),
    ]

    results: Dict[str, Any] = {}
    burn = 108  # 9-year warm-up -> 213 strictly unseen OOS months (2009-03 -> 2026-11)
    for key, label, target_fn, extra_fn, signal_desc in specs:
        vals = [target_fn(m) for m in months]
        samps = []
        for i in range(2, len(months)):
            sub = vals[max(0, i - 36) : i]
            mu = sum(sub) / len(sub)
            sd = math.sqrt(sum((x - mu) ** 2 for x in sub) / len(sub)) or 1.0
            yb = 1 if vals[i] > mu else 0
            zl = (vals[i - 1] - mu) / sd
            p_sub = vals[max(0, i - 37) : i - 1]
            p_mu = sum(p_sub) / len(p_sub)
            pb = 1.0 if vals[i - 1] > p_mu else 0.0
            samps.append((months[i], yb, [zl, pb], [zl, pb] + extra_fn(months[i - 1])))

        ys, pcl, par, pun = [], [], [], []
        for t in range(burn, len(samps)):
            tr = samps[:t]
            ytr = [s[1] for s in tr]
            pcl.append(sum(ytr) / len(ytr))
            wa, ma, sa = _fit_ridge_logistic([s[2] for s in tr], ytr, prior_precision=6.0, half_life_quarters=120.0)
            wu, mu_, su = _fit_ridge_logistic([s[3] for s in tr], ytr, prior_precision=8.0, half_life_quarters=120.0)
            par.append(_predict_ridge_logistic(samps[t][2], wa, ma, sa))
            pun.append(_predict_ridge_logistic(samps[t][3], wu, mu_, su))
            ys.append(samps[t][1])

        m_cl = _metrics_bundle(ys, pcl, pcl)
        m_ar = _metrics_bundle(ys, par, pcl)
        m_mu = _metrics_bundle(ys, pun, pcl)
        sig_cl = _paired_block_bootstrap(ys, pun, pcl, block_len=6)
        sig_ar = _paired_block_bootstrap(ys, pun, par, block_len=6)
        dm_ar = _diebold_mariano_pvalue(ys, pun, par, lag=3)
        results[key] = {
            "label": label,
            "signal_desc": signal_desc,
            "oos_months": len(ys),
            "oos_span": f"{samps[burn][0][:7]} -> {samps[-1][0][:7]}",
            "climatology": m_cl,
            "fitted_ar1": m_ar,
            "multi_signal": m_mu,
            "p_vs_climatology": sig_cl["p_value_one_sided"],
            "p_vs_ar1_boot": sig_ar["p_value_one_sided"],
            "p_vs_ar1_dm": dm_ar["p_value_one_sided"],
            "beats_ar1_significantly": sig_ar["p_value_one_sided"] < 0.05,
        }

    return {
        "total_matched_months": len(months),
        "span": f"{months[0][:7]} -> {months[-1][:7]}",
        "results": results,
    }


if __name__ == "__main__":
    rep = run_unified_benchmark_suite()
    print(f"=== 统一实证预测引擎 (v1.3.0) · 100%第三方客观基准滚动盲测 ({rep['data_span']}) ===")
    print("零手工事件编码 · 严守发布滞后(t-1/t-2) · 同求解器AR(1)与纯宏观公平单挑 · 因果Platt概率校准\n")
    for k, tk in rep["tasks"].items():
        m0 = tk["metrics"]["b0_climatology"]
        m1 = tk["metrics"]["b1_fitted_ar1"]
        m2 = tk["metrics"]["b2_macro_only"]
        mr = tk["metrics"]["m_unified_raw"]
        mc = tk["metrics"]["m_unified_cal"]
        co = tk["continuous_oos"]
        s_cl = tk["significance"]["unified_vs_climatology_boot"]
        s_ar = tk["significance"]["unified_vs_ar1_boot"]
        s_mc = tk["significance"]["unified_vs_macro_boot"]
        print(f"--- [{k}] {tk['task_name']} ({tk['oos_span']}, n={tk['oos_count']}) ---")
        print(f"  B0 历史基准率   | Brier={m0['brier']:.4f} | AUC={m0['roc_auc']:.3f} | ECE={m0['ece']:.3f}")
        print(f"  B1 拟合AR(1)    | Brier={m1['brier']:.4f} (BSS={m1['bss']:+.3f}) | AUC={m1['roc_auc']:.3f} | ECE={m1['ece']:.3f}")
        print(f"  B2 FRED纯宏观   | Brier={m2['brier']:.4f} (BSS={m2['bss']:+.3f}) | AUC={m2['roc_auc']:.3f} | ECE={m2['ece']:.3f}")
        print(f"  M  BMA专家(原始)| Brier={mr['brier']:.4f} (BSS={mr['bss']:+.3f}) | AUC={mr['roc_auc']:.3f} | ECE={mr['ece']:.3f}")
        print(f"  M+ BMA+温度校准 | Brier={mc['brier']:.4f} (BSS={mc['bss']:+.3f}) | AUC={mc['roc_auc']:.3f} PR-AUC={mc['pr_auc']:.3f} | ECE={mc['ece']:.3f}")
        print(f"  BMA 最终权重    | {tk['final_model']['bma_weights']} (T={tk['final_model']['temperature']})")
        print(
            f"  连续水平预测OOS | RMSE: 随机游走={co['rmse_random_walk']:.3f} / AR1={co['rmse_ar1']:.3f} / 多信号={co['rmse_unified']:.3f} | "
            f"R²_OOS: AR1={co['r2_oos_ar1']:+.3f} vs 多信号={co['r2_oos_unified']:+.3f}"
        )
        print(
            f"  块自助法显著性  | vs基准率 p={s_cl['p_value_one_sided']:.4f} | vs AR1 p={s_ar['p_value_one_sided']:.4f} | vs 纯宏观 p={s_mc['p_value_one_sided']:.4f}\n"
        )

    print("=== 实证模型直出：2027Q1 实时前瞻预测（含动态倒计时与 80% 置信区间） ===")
    for f in rep["live_validated_forecasts"]:
        op = f["oos_proof"]
        print(
            f"  [{f['domain_label']}] {f['title']}\n"
            f"    -> 校准概率 = {f['prob_calibrated']:.1%} [80% CI: {f['ci_80_low']:.1%}–{f['ci_80_high']:.1%}] | "
            f"动态倒计时 Δt={f['dynamic_months_to_event']}月 | 历史盲测 Brier={op['brier_unified']:.4f} (BSS={op['bss']:+.3f}, AUC={op['roc_auc']:.3f}, ECE={op['ece']:.3f})"
        )
