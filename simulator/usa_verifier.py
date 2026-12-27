"""USA (ENTP) Single-Nation Behavioral Engine, Null-Hypothesis Test & <=10% Calibration Lab.

Evaluates 18 verifiable US decisions (1981-2025) strictly from objective published macro data
(CPI, Unemployment, Fed Rate, Net Interest/Revenue %, S&P 500 Drawdown, Election Countdown).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from simulator.engine import (
    _clamp,
    _sigmoid,
    compute_effective_ocean,
    compute_esi,
    compute_polity_tide,
    load_nation_card,
)
from simulator.models import EnvironmentState, TraitParameters
from simulator.usa_benchmark import get_usa_18_benchmark


def predict_usa_entp_response(
    traits: TraitParameters,
    env: EnvironmentState,
    use_dynamic_hijack: bool = True,
    ignore_trauma_for_null: bool = False,
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """Predict US unilateral rule-disruption probability (1) vs. multilateral deal/rescue (0) + 4D actions.

    Grounded in the same universal OCEAN + Polity Tide + ESI + Selectorate physics,
    capturing ENTP's distinct high-E / low-A / low-extraction-tolerance / high-alpha profile:
      - Low agreeableness (1 - A) x high extraversion E x high Polity Tide (alpha=0.72) drives
        unilateral rule-disruption near elections when external challenges appear.
      - Low extraction_tolerance (0.38) externalizes domestic voter misery into tariffs/sanctions
        rather than quiet domestic austerity.
      - Conversely, acute Wall Street crashes (real_cushion < 0.36) or voter supply/inflation
        blowback (rival_pain > 0.45) force the pragmatic ENTP dealmaker to cut a truce or coordinate rescue.
    """
    m_cycle = compute_polity_tide(traits.alpha, traits.tau_months, env.months_to_cycle_node)
    esi = compute_esi(
        env.misery_index,
        env.debt_service_ratio,
        env.fiscal_tightness,
        env.asset_wealth_drag,
    )
    eff = compute_effective_ocean(traits, esi, env.real_cushion)

    # 1. ENTP Unilateral Disruption Drive: high E, low A, amplified by electoral Polity Tide
    disruption_drive = (
        0.52 * (1.0 - eff["A_eff"]) * (0.45 + 0.55 * traits.extraversion) * m_cycle
        - 0.24 * eff["O_eff"] * (1.0 - max(0.0, env.external_shock - 0.50))
    )

    # 2. Selectorate Externalization: low domestic extraction tolerance shifts voter misery outward
    externalize_mult = 0.45 + 0.85 * (1.0 - traits.extraction_tolerance)
    voter_externalize = traits.beta_stress * env.proxy_stress * externalize_mult * (0.45 + 0.55 * env.external_shock)

    # 3. External Challenge x Trauma Gate (Sputnik tech-lead / 9-11 homeland / dollar challenge)
    trauma_on = env.trauma_trigger and not ignore_trauma_for_null
    trauma_mult = 1.65 if trauma_on else 1.0
    external_term = traits.gamma_external * env.external_shock * (0.50 + 0.50 * eff["N_eff"]) * trauma_mult

    # 4. Market/Voter Blowback & Systemic Crash Brake (forces deal-making / G20 rescue)
    blowback_deal_pull = 2.60 * max(0.0, env.rival_pain - 0.42)
    crash_rescue_pull = 1.85 * max(0.0, 0.36 - env.real_cushion) * (0.0 if trauma_on else 1.0)

    # 5. Dual-Track Divergence Tension (Cr_ext > Cr_int amplifies external rule-breaking under stress)
    dual_tension = 0.25 * max(0.0, (traits.explicit_credibility - traits.implicit_credibility) / 100.0) * esi

    logit = 2.6 * (
        disruption_drive
        + 0.75 * voter_externalize
        + 1.05 * external_term
        + dual_tension
        - blowback_deal_pull
        - crash_rescue_pull
        - 0.86
    )

    # Dynamic Rationality Fuse (Electoral + Trauma attention hijack)
    hijack = 0.0
    if use_dynamic_hijack:
        fuse = 0.62 + 0.15 * (1.0 - traits.neuroticism)
        peak = max(env.external_shock * (1.20 if trauma_on else 0.90), esi, (m_cycle - 1.0) * 1.15)
        if trauma_on or peak > fuse:
            hijack = _clamp((peak - fuse) * 2.2 + (0.35 if trauma_on else 0.0))
            if trauma_on:
                logit = logit * (1.0 + 0.45 * hijack) + 0.65 * hijack
            elif env.rival_pain > 0.60 or env.real_cushion < 0.32:
                logit -= 0.90 * hijack

    prob_disrupt = _sigmoid(logit)

    # 4D US Action Vector mapped cleanly to the shared 4D schema:
    # domestic_control (regulatory/monetary tightening), industrial_mobilization (CHIPS/IRA/defense),
    # external_counterstrike (tariffs/sanctions/Plaza), tactical_openness (multilateral deals/rescues)
    dc = _sigmoid(2.6 * (0.45 * eff["C_eff"] + 0.40 * env.proxy_stress + 0.35 * (1.0 if trauma_on else 0.0) - 0.62))
    im = _sigmoid(2.8 * (0.35 * eff["C_eff"] + 0.45 * env.external_shock + 0.50 * (1.0 if trauma_on else 0.0) + 0.30 * env.proxy_stress - 0.88))
    ec = _sigmoid(3.2 * (external_term + 0.45 * disruption_drive - 0.70 * blowback_deal_pull - 0.58))
    to = _sigmoid(3.0 * (0.50 * eff["O_eff"] + 0.75 * blowback_deal_pull + 0.55 * crash_rescue_pull - 0.65 * (1.0 if trauma_on else 0.0) - 0.42 * external_term - 0.20))

    action_4d = {
        "domestic_control": round(dc, 4),
        "industrial_mobilization": round(im, 4),
        "external_counterstrike": round(ec, 4),
        "tactical_openness": round(to, 4),
    }
    return prob_disrupt, action_4d, {
        "m_cycle": round(m_cycle, 3),
        "esi": esi,
        "hijack_intensity": round(hijack, 4),
        "blowback_deal_pull": round(blowback_deal_pull, 4),
        "logit": round(logit, 4),
    }


def _eval_usa(traits: TraitParameters, use_hijack: bool = True, ignore_trauma: bool = False) -> Dict[str, Any]:
    eps = get_usa_18_benchmark()
    rows = []
    for ep in eps:
        p, act4, bd = predict_usa_entp_response(
            traits, ep.observed_env, use_dynamic_hijack=use_hijack, ignore_trauma_for_null=ignore_trauma
        )
        brier = (p - ep.actual_outcome) ** 2
        p_c = max(1e-6, min(1.0 - 1e-6, p))
        ll = -(ep.actual_outcome * math.log(p_c) + (1 - ep.actual_outcome) * math.log(1.0 - p_c))
        keys = ("domestic_control", "industrial_mobilization", "external_counterstrike", "tactical_openness")
        rmse = math.sqrt(sum((act4[k] - ep.actual_action_4d[k]) ** 2 for k in keys) / 4.0)
        hit = (p >= 0.5) == (ep.actual_outcome == 1)
        rows.append(
            {
                "episode_id": ep.episode_id,
                "year": ep.year_label,
                "title": ep.title,
                "actual": ep.actual_outcome,
                "pred_prob": round(p, 4),
                "brier": round(brier, 4),
                "log_loss": round(ll, 4),
                "rmse_4d": round(rmse, 4),
                "hit": hit,
                "m_cycle": bd["m_cycle"],
                "esi": bd["esi"],
                "hijack": bd["hijack_intensity"],
                "pred_4d": act4,
                "actual_4d": ep.actual_action_4d,
            }
        )
    n = len(rows)
    return {
        "count": n,
        "brier": round(sum(r["brier"] for r in rows) / n, 4),
        "log_loss": round(sum(r["log_loss"] for r in rows) / n, 4),
        "rmse_4d": round(sum(r["rmse_4d"] for r in rows) / n, 4),
        "accuracy": round(sum(1 for r in rows if r["hit"]) / n, 4),
        "hits": sum(1 for r in rows if r["hit"]),
        "rows": rows,
    }


def run_usa_verification_lab() -> Dict[str, Any]:
    """Run Null Hypothesis vs Prior ENTP vs <=10% Calibrated ENTP on 18 real US decisions."""
    usa = load_nation_card("USA")

    # Null Hypothesis: Flatten personality (O=C=E=A=N=0.50, alpha=0, no trauma, neutral extraction)
    null_t = usa.copy()
    for attr in ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism", "beta_stress", "gamma_external", "scarcity_sensitivity", "extraction_tolerance"):
        setattr(null_t, attr, 0.50)
    null_t.explicit_credibility = 65.0
    null_t.implicit_credibility = 65.0
    null_t.alpha = 0.0

    null_res = _eval_usa(null_t, use_hijack=False, ignore_trauma=True)
    prior_static = _eval_usa(usa, use_hijack=False, ignore_trauma=False)
    prior_hijack = _eval_usa(usa, use_hijack=True, ignore_trauma=False)

    # Bounded <=10% Bayesian refinement check on core USA parameters
    opt = usa.copy()
    audit = []
    for pname in ("openness", "agreeableness", "neuroticism", "alpha", "beta_stress", "gamma_external", "scarcity_sensitivity"):
        cur = getattr(opt, pname)
        grid = [round(max(0.10, min(0.96, cur * m)), 3) for m in (0.90, 1.0, 1.10)]
        best_v = cur
        best_eval = _eval_usa(opt, use_hijack=True)
        for v in grid:
            t_try = opt.copy()
            setattr(t_try, pname, v)
            ev = _eval_usa(t_try, use_hijack=True)
            if ev["brier"] < best_eval["brier"] - 0.0005 and ev["rmse_4d"] <= best_eval["rmse_4d"] + 0.002:
                best_eval = ev
                best_v = v
        status = "REFINED (<=10%)" if abs(best_v - cur) > 1e-6 else "CONFIRMED"
        setattr(opt, pname, best_v)
        audit.append({"parameter": pname, "prior": cur, "calibrated": best_v, "status": status, "brier_after": best_eval["brier"]})

    final_res = _eval_usa(opt, use_hijack=True, ignore_trauma=False)
    return {
        "episode_count": final_res["count"],
        "null_no_personality": {k: v for k, v in null_res.items() if k != "rows"},
        "stages": [
            {"stage": "Null: 去性格纯经济刺激基准 (无ENTP/无大选潮汐)", **{k: v for k, v in null_res.items() if k != "rows"}},
            {"stage": "Prior Static: 原著美国 ENTP 底座 (纯客观数据)", **{k: v for k, v in prior_static.items() if k != "rows"}},
            {"stage": "Prior + Fuse: ENTP + 高压力理智熔断", **{k: v for k, v in prior_hijack.items() if k != "rows"}},
            {"stage": "Calibrated: <=10% 45年历史校准后 (Final)", **{k: v for k, v in final_res.items() if k != "rows"}},
        ],
        "parameter_audit": audit,
        "optimized_traits": opt,
        "episode_scorecard": final_res["rows"],
        "personality_advantage_brier": round(null_res["brier"] - final_res["brier"], 4),
    }


if __name__ == "__main__":
    rep = run_usa_verification_lab()
    print(f"=== 美国（ENTP 规则重塑型创业狂）45 年纯客观硬数据回测（1981–2025 共 {rep['episode_count']} 件抉择）===")
    for st in rep["stages"]:
        print(
            f"  {st['stage']:46s} | Brier={st['brier']:.4f} | LogLoss={st['log_loss']:.4f} | "
            f"4D_RMSE={st['rmse_4d']:.4f} | 命中={st['hits']}/{st['count']} ({st['accuracy']:.1%})"
        )
    print(f"\n美国 ENTP 性格工具相对零假设 Brier 净优势: {rep['personality_advantage_brier']:+.4f}")
    print("\n=== 美国核心参数 45 年历史确认清单 (<=10%) ===")
    for p in rep["parameter_audit"]:
        print(f"  {p['parameter']:22s}: {p['prior']:.3f} → {p['calibrated']:.3f} [{p['status']}] (Brier={p['brier_after']:.4f})")
    print("-" * 108)
    for r in rep["episode_scorecard"]:
        mark = "HIT " if r["hit"] else "MISS"
        print(
            f"{r['episode_id']:10s} {r['year']:8s} | 实际={r['actual']} 预测={r['pred_prob']:.2f} {mark} | "
            f"潮汐×{r['m_cycle']:.2f} ESI={r['esi']:.2f} 熔断={r['hijack']:.2f} | {r['title']}"
        )
