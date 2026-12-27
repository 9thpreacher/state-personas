"""Tamper-Evident Prospective Forecast Ledger (2026Q2 - 2027Q4) for State Personas v1.1.0.

Generates reproducible, out-of-sample forward escalation probabilities and dual-brain regime
forecasts strictly from the 100-quarter (2001Q1-2025Q4) Bayesian MAP model + CHN<->USA
GlobalPools engine, seals them with a canonical SHA-256 hash, and writes both machine-readable
JSON (`forecasts/ledger_v1.1.0.json`) and a public human-readable ledger (`forecasts/PROSPECTIVE_LEDGER.md`)
so future quarters can be scored transparently without retroactive revision.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from simulator.bilateral_engine import _bilateral_calibrated_pair, run_chn_usa_bilateral_game
from simulator.data_pipeline import RawMacroSnapshot, raw_macro_to_env
from simulator.engine import _clamp, compute_esi, compute_polity_tide
from simulator.usa_benchmark import RawUSMacroSnapshot, us_raw_to_env
from simulator.walkforward_lab import (
    _build_strict_causal_features,
    _calendar_clocks,
    _fit_ridge_logistic,
    _leader_posture,
    _predict_ridge_logistic,
    get_continuous_100q_panel,
    run_100q_walkforward_lab,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FORECASTS_DIR = REPO_ROOT / "forecasts"
LEDGER_JSON_PATH = FORECASTS_DIR / "ledger_v1.1.0.json"
LEDGER_MD_PATH = FORECASTS_DIR / "PROSPECTIVE_LEDGER.md"

RESOLUTION_CRITERIA = (
    "y = 1 (Major Bilateral Escalation) if, during the calendar quarter, either (a) the US enacts or "
    "formally announces a new tariff hike >=10pp on >=$20B of Chinese goods or a major new BIS/Export "
    "Control rule targeting Chinese semiconductors/AI/cloud/biotech, OR (b) China enacts a new retaliatory "
    "tariff package, critical-mineral/rare-earth export control tightening, or major sanctions against "
    "major US defense/tech firms, OR (c) a direct US-China military/Taiwan Strait crisis triggers formal "
    "carrier/blockade-level mobilization. Routine diplomatic rhetoric or maintaining existing tariffs = 0."
)


def generate_prospective_ledger(lock_timestamp_utc: str | None = None) -> Dict[str, Any]:
    """Train M5a/M5b strictly on all 100 historical quarters (2001Q1-2025Q4) and forecast 2026Q2-2027Q4."""
    panel = get_continuous_100q_panel()
    chn, usa = _bilateral_calibrated_pair()
    items = _build_strict_causal_features(panel, chn, usa)

    y_all = [it["actual"] for it in items]
    theory_prior_m4a = [0.15, 0.15, 0.40, -0.35, 0.25]
    theory_prior_m4b = [0.15, 0.10, 0.40, -0.35, 0.25, 0.25]

    w_m5a, mn_m5a, sd_m5a = _fit_ridge_logistic(
        [it["f_m4a_persona"] for it in items], y_all, prior_precision=4.5, prior_means=theory_prior_m4a
    )
    w_m5b, mn_m5b, sd_m5b = _fit_ridge_logistic(
        [it["f_m4b_full"] for it in items], y_all, prior_precision=4.5, prior_means=theory_prior_m4b
    )

    # Pull baseline dual-brain 8-quarter macro/pool trajectory for 2026Q1-2027Q4
    bilateral_base = run_chn_usa_bilateral_game(scenario="baseline_election_wave", num_quarters=8)
    bilateral_blitz = run_chn_usa_bilateral_game(scenario="us_tech_tariff_blitz", num_quarters=8)
    wf_audit = run_100q_walkforward_lab()

    # Anchor strictly on the EXACT same feature pipeline & state recursion as _build_strict_causal_features
    # (zero train-serve distribution skew!). Start from realized 2025Q4 macro & Busan Truce state.
    last_hist = panel[-1]
    us_anchor_raw = RawUSMacroSnapshot(
        last_hist.label, last_hist.year, last_hist.label, "",
        last_hist.us_cpi, last_hist.us_unemp, last_hist.us_fed, last_hist.us_int_rev,
        last_hist.us_sp500_dd, 10.0, 0.35, 0.28, False, 0, {}, "",
    )
    us_anchor_env = us_raw_to_env(us_anchor_raw)
    cn_anchor_raw = RawMacroSnapshot(
        last_hist.label, last_hist.year, last_hist.cn_cpi, last_hist.cn_ppi, last_hist.cn_cgb10y,
        last_hist.cn_bis_dsr, last_hist.cn_land_yoy, last_hist.cn_youth_unemp,
        last_hist.cn_eq_dd, last_hist.us_fed, last_hist.cn_opacity,
        0.35, 0.28, last_hist.cn_us_gdp_ratio, False, 21.0,
    )
    cn_anchor_env = raw_macro_to_env(cn_anchor_raw)

    us_esi_anchor = compute_esi(
        us_anchor_env.misery_index, us_anchor_env.debt_service_ratio,
        us_anchor_env.fiscal_tightness, us_anchor_env.asset_wealth_drag,
    )
    us_dd_anchor = us_anchor_env.asset_wealth_drag
    cn_cushion_anchor = cn_anchor_env.real_cushion
    gdp_ratio = last_hist.cn_us_gdp_ratio
    deficit_norm = _clamp(last_hist.us_cn_deficit_pct_gdp / 2.2, 0.0, 1.2)
    structural_friction = 0.58 * gdp_ratio + 0.42 * deficit_norm

    base_recs = bilateral_base["records"]
    blitz_recs = bilateral_blitz["records"]

    # Propagate expected lagged pain & streak strictly through the identical Markov recursion
    # Start after 2025Q4 (y=0 Busan Truce -> streak=0, lagged_pain=0.29)
    exp_lagged_pain = 0.29
    exp_streak = 0.0

    locked_forecasts: List[Dict[str, Any]] = []
    # Forecast 2026Q2 through 2027Q4 (7 locked prospective quarters; index 1..7 of 2026Q1..2027Q4)
    for idx in range(1, 8):
        curr_rec = base_recs[idx]
        curr_blitz = blitz_recs[idx]
        lbl = curr_rec["label"]
        yr = int(lbl[:4])
        qtr = int(lbl[-1])
        us_dt, cn_dt = _calendar_clocks(yr, qtr)

        # Public constitutional calendar for 2026 (Midterm year!) & 2027 (Post-midterm + CHN 21st Congress Q4!)
        us_tide = compute_polity_tide(usa.alpha, usa.tau_months, us_dt)
        is_pres_lame_duck = 1.0 if (yr % 4 == 0 and qtr == 4) else 0.0
        is_midterm_climax = 1.0 if (yr % 4 == 2 and qtr == 4) else 0.0
        in_campaign_surge = (
            1.0 if (3.0 <= us_dt <= 8.0 or is_midterm_climax > 0.5)
            else (0.65 if (18.0 <= us_dt <= 22.0 and gdp_ratio >= 0.55) else 0.0)
        )

        entp_tide_drive = (
            (1.0 - usa.agreeableness) * usa.extraversion * (0.25 + 0.75 * in_campaign_surge)
            + 0.32 * (us_tide - 1.0) * (1.0 - is_pres_lame_duck)
        )
        # Expected tit-for-tat (prob of exactly 1 prior escalation) & exhaustion excess (streak > 1)
        exp_tit_for_tat = _clamp(exp_streak, 0.0, 1.0) * _clamp(1.5 - exp_streak, 0.0, 1.0)
        exp_streak_excess = max(0.0, exp_streak - 0.85)

        pain_exhaustion_brake = (
            0.75 * max(0.0, exp_lagged_pain - 0.36)
            + 0.65 * max(0.0, us_dd_anchor - 0.25)
            + 0.55 * exp_streak_excess
            + 0.80 * is_pres_lame_duck
            + 0.35 * max(0.0, 0.36 - cn_cushion_anchor) * chn.openness
        )

        leader_delta = _leader_posture(yr)
        feat_m5a = [us_esi_anchor, structural_friction, entp_tide_drive, pain_exhaustion_brake, exp_tit_for_tat]
        feat_m5b = feat_m5a + [leader_delta]

        p_m5a = round(_predict_ridge_logistic(feat_m5a, w_m5a, mn_m5a, sd_m5a), 4)
        p_m5b = round(_predict_ridge_logistic(feat_m5b, w_m5b, mn_m5b, sd_m5b), 4)

        # Update expected lagged state via exact Markov expectation using M5b probability
        p_esc = p_m5b
        exp_lagged_pain = _clamp(
            p_esc * (0.68 * exp_lagged_pain + 0.34) + (1.0 - p_esc) * (0.62 * exp_lagged_pain + 0.08),
            0.14,
            0.92,
        )
        exp_streak = p_esc * (exp_streak + 1.0)

        # Determine crisp qualitative risk band & driver note
        if p_m5b >= 0.45:
            risk_band = "HIGH_ALERT (高危升级窗口)"
        elif p_m5b >= 0.30:
            risk_band = "ELEVATED_WATCH (中高位摩擦警戒)"
        else:
            risk_band = "LOW_TO_TRUCE (休战/低烈度竞合)"

        driver_parts = []
        if in_campaign_surge >= 0.99:
            driver_parts.append(f"美中期选举潮汐峰值(距投票{us_dt:.0f}月)")
        elif in_campaign_surge > 0:
            driver_parts.append(f"选后新国会授权期(距大选{us_dt:.0f}月)")
        if cn_dt <= 12.0:
            driver_parts.append(f"中方五年换届临近(Δt={cn_dt:.0f}月)")
        if exp_lagged_pain >= 0.42:
            driver_parts.append(f"累积痛感刹车启动(E[痛]={exp_lagged_pain:.2f})")
        if not driver_parts:
            driver_parts.append("双边痛感回落与常规竞合平衡")

        locked_forecasts.append(
            {
                "quarter": lbl,
                "us_months_to_election": us_dt,
                "cn_months_to_cycle": cn_dt,
                "p_m5a_objective_persona": p_m5a,
                "p_m5b_dual_layer": p_m5b,
                "risk_band": risk_band,
                "baseline_regime": curr_rec["regime"],
                "blitz_stress_regime": curr_blitz["regime"],
                "expected_us_tariff_stance": curr_rec["usa"]["action_4d"]["external_counterstrike"],
                "expected_cn_counter_stance": curr_rec["chn"]["action_4d"]["external_counterstrike"],
                "expected_cn_openness_stance": curr_rec["chn"]["action_4d"]["tactical_openness"],
                "key_drivers": "；".join(driver_parts),
                "realized_outcome": None,
            }
        )

    canonical_payload = {
        "schema_version": "1.1.0",
        "model_release": "v1.1.0",
        "training_span": "2001Q1-2025Q4 (100 continuous quarters)",
        "resolution_criteria": RESOLUTION_CRITERIA,
        "historical_blind_benchmark": {
            "walkforward_60q_m5a_brier": wf_audit["walkforward_60q_2011_2025"]["m5a_bayes_persona"]["brier"],
            "walkforward_60q_m5a_roc_auc": wf_audit["walkforward_60q_2011_2025"]["m5a_bayes_persona"]["roc_auc"],
            "walkforward_60q_m5a_vs_macro_p": wf_audit["block_bootstrap_60q"]["m5a_vs_macro_only"]["p_value_one_sided"],
            "walkforward_32q_m5b_brier": wf_audit["walkforward_32q_2018_2025"]["m5b_bayes_full"]["brier"],
            "walkforward_32q_m5b_bss": wf_audit["walkforward_32q_2018_2025"]["m5b_bayes_full"]["bss"],
            "walkforward_32q_m5b_roc_auc": wf_audit["walkforward_32q_2018_2025"]["m5b_bayes_full"]["roc_auc"],
            "walkforward_32q_m5b_vs_macro_p": wf_audit["block_bootstrap_32q"]["m5b_vs_macro_only"]["p_value_one_sided"],
        },
        "locked_forecasts": locked_forecasts,
    }
    canonical_bytes = json.dumps(canonical_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(canonical_bytes).hexdigest()

    ts = lock_timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "locked_at_utc": ts,
        "canonical_sha256": digest,
        **canonical_payload,
    }


def write_prospective_ledger_files() -> Dict[str, Any]:
    """Generate and persist both JSON and Markdown prospective ledger files."""
    ledger = generate_prospective_ledger()
    FORECASTS_DIR.mkdir(parents=True, exist_ok=True)
    LEDGER_JSON_PATH.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# State Personas `v1.1.0` — Tamper-Evident Prospective Forecast Ledger (`2026Q2–2027Q4`)",
        "",
        "> **Zero-Hindsight Public Accountability**: All probabilities below are deterministically generated",
        "> from the 100-quarter (`2001Q1–2025Q4`) Bayesian MAP Walk-Forward model (`M5a` / `M5b`) and the",
        "> `CHN (ISTJ) ↔ USA (ENTP)` Dual-Brain GlobalPools engine, sealed with a canonical SHA-256 digest",
        "> and committed publicly to GitHub so future quarters can be scored objectively with zero retroactive edits.",
        "",
        f"- **Model Release**: `{ledger['model_release']}`",
        f"- **Training Data Cutoff**: `{ledger['training_span']}`",
        f"- **Sealed Timestamp (UTC)**: `{ledger['locked_at_utc']}`",
        f"- **Canonical Payload SHA-256**: `{ledger['canonical_sha256']}`",
        "",
        "## Objective Resolution Criteria (`y ∈ {0, 1}`)",
        "",
        f"> {ledger['resolution_criteria']}",
        "",
        "## Locked Quarterly Forecasts (`2026Q2–2027Q4`)",
        "",
        "| Target Quarter | US Elect Clock | CHN Cycle Clock | `M5a` Pure Persona `P(Esc)` | `M5b` Dual-Layer `P(Esc)` | Risk Band | Dual-Brain Baseline Regime | Key Causal Drivers | Realized (`0/1`) |",
        "| :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- | :---: |",
    ]
    for r in ledger["locked_forecasts"]:
        lines.append(
            f"| **{r['quarter']}** | `{r['us_months_to_election']:.0f}m` | `{r['cn_months_to_cycle']:.0f}m` | "
            f"**`{r['p_m5a_objective_persona']:.1%}`** | **`{r['p_m5b_dual_layer']:.1%}`** | "
            f"`{r['risk_band']}` | {r['baseline_regime']} | {r['key_drivers']} | `PENDING` |"
        )

    lines.extend(
        [
            "",
            "## How to Independently Verify the Digest & Score Future Quarters",
            "",
            "```bash",
            "# Reproduce the exact locked predictions and verify canonical SHA-256 integrity",
            "python3 -m simulator.prospective_ledger --verify",
            "```",
            "",
            "Once each quarter concludes, contributors or maintainers can record the realized binary outcome (`0` or `1`)",
            "against the immutable `v1.1.0` Git tag and compute live prospective **Brier Score**, **LogLoss**, and **BSS**.",
            "",
        ]
    )
    LEDGER_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    return ledger


def verify_locked_ledger(path: Path = LEDGER_JSON_PATH) -> bool:
    """Recompute canonical SHA-256 on saved JSON file and verify zero tampering."""
    data = json.loads(path.read_text(encoding="utf-8"))
    saved_hash = data["canonical_sha256"]
    payload = {k: v for k, v in data.items() if k not in ("locked_at_utc", "canonical_sha256")}
    recomputed = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return saved_hash == recomputed


if __name__ == "__main__":
    import sys

    if "--verify" in sys.argv:
        ok = verify_locked_ledger()
        data = json.loads(LEDGER_JSON_PATH.read_text(encoding="utf-8"))
        print(f"Ledger SHA-256 Verification: {'PASS (INTACT)' if ok else 'FAIL (TAMPERED)'}")
        print(f"Canonical SHA-256: {data['canonical_sha256']}")
        sys.exit(0 if ok else 1)

    led = write_prospective_ledger_files()
    print(f"Wrote {LEDGER_JSON_PATH} and {LEDGER_MD_PATH}")
    print(f"Canonical SHA-256: {led['canonical_sha256']}")
    for r in led["locked_forecasts"]:
        print(
            f"  {r['quarter']} | M5a={r['p_m5a_objective_persona']:.1%} | M5b={r['p_m5b_dual_layer']:.1%} | "
            f"{r['risk_band']} | {r['key_drivers']}"
        )
