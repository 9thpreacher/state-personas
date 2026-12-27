"""2018-2025 CHN (ISTJ) <-> USA (ENTP) Bilateral Historical Replay & Error-Weighted Calibration.

Closes the validation gap for the coupled dual-brain game:
  1. Replays 12 chronological CHN<->USA milestones (2018Q2 - 2025Q4) through the 4 Shared
     Global Physical Pools (with dynamic state carryover between steps).
  2. Splits strictly chronologically into:
       - Calibration split: 2018Q2 - 2023Q4 (8 milestones)
       - Out-of-Sample Blind Test split: 2024Q2 - 2025Q4 (4 milestones: EV tariffs, 2025Q1/Q2
         triple-digit tariff & rare-earth clash, 2025Q4 Busan Truce)
  3. Applies Onion-Peeling bilateral calibration strictly on 2018-2023:
       - Layer 2: Tune GlobalPools coupling transmission coefficients
       - Layer 3: Use per-episode historical error magnitudes (`1 + 2*|err|`) as weights to
         update CHN and USA personality parameters separately (strictly capped <= 10%).
  4. Evaluates strictly Out-of-Sample on 2024-2025 to prove genuine generalization.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

from simulator.bilateral_engine import GlobalPools, _calibrated_traits_pair
from simulator.engine import _cap_delta, _clamp, predict_multidimensional_response
from simulator.models import EnvironmentState, TraitParameters
from simulator.usa_verifier import predict_usa_entp_response


@dataclass(frozen=True)
class BilateralMilestone:
    """One verifiable chronological CHN<->USA bilateral interaction step (2018-2025)."""

    milestone_id: str
    label: str
    title: str
    is_oos: bool  # True for 2024-2025 strict blind test split
    # Pre-step observable clocks & macro conditions
    us_months_to_election: float
    cn_months_to_cycle: float
    us_misery: float
    us_fiscal_tight: float
    us_asset_drag: float
    us_real_cushion: float
    cn_misery: float
    cn_dsr: float
    cn_fiscal_tight: float
    cn_asset_drag: float
    cn_real_cushion: float
    # External/event triggers occurring at this milestone
    us_trauma: bool
    cn_trauma: bool
    external_escalation_pulse: float  # >0 new unilateral escalation; <0 external thaw/summit initiative
    # Verifiable bilateral ground truth
    us_actual: int          # 1 = tariff/sanction escalation; 0 = truce/dialogue/stabilization
    cn_actual: int          # 1 = counterstrike/mobilization; 0 = truce/openness/stabilization
    us_actual_tariff: float
    us_actual_deal: float
    cn_actual_counter: float
    cn_actual_open: float


@dataclass
class PoolCouplingWeights:
    """Tunable GlobalPools transmission coefficients (Layer 2)."""

    minerals_pass_through: float = 0.42   # CHN counterstrike -> critical_minerals_pain
    us_pressure_pass_through: float = 0.55  # USA tariff -> CHN external_shock
    truce_cooling_gain: float = 0.22      # Mutual deal/openness -> tension cooling


def get_bilateral_2018_2025_milestones() -> List[BilateralMilestone]:
    """Return 12 chronological verifiable CHN<->USA milestones (8 train: 2018-2023, 4 OOS: 2024-2025)."""
    return [
        # --- CALIBRATION SPLIT: 2018Q2 - 2023Q4 (8 milestones) ---
        BilateralMilestone(
            "BI-2018Q2", "2018Q2", "301关税与中兴制裁打响，中方对等反制并启动备胎", False,
            5.0, 18.0, 0.22, 0.40, 0.16, 0.72, 0.38, 0.78, 0.42, 0.40, 0.58,
            True, True, 0.35, 1, 1, 0.86, 0.22, 0.76, 0.28,
        ),
        BilateralMilestone(
            "BI-2018Q4", "2018Q4", "美股深跌后布宜诺斯艾利斯 G20 90天停火谈判", False,
            24.0, 12.0, 0.28, 0.42, 0.40, 0.56, 0.42, 0.78, 0.46, 0.54, 0.52,
            False, False, -0.22, 0, 0, 0.40, 0.68, 0.34, 0.66,
        ),
        BilateralMilestone(
            "BI-2019Q2", "2019Q2", "美方关税升至25%并将华为列入实体清单，中方反击", False,
            18.0, 36.0, 0.26, 0.44, 0.18, 0.66, 0.46, 0.79, 0.50, 0.44, 0.52,
            True, True, 0.32, 1, 1, 0.88, 0.20, 0.74, 0.28,
        ),
        BilateralMilestone(
            "BI-2019Q4", "2019Q4", "农业/供应链痛感反噬，双方签署第一阶段经贸休战协议", False,
            11.0, 30.0, 0.30, 0.46, 0.12, 0.64, 0.48, 0.80, 0.52, 0.46, 0.48,
            False, False, -0.26, 0, 0, 0.34, 0.76, 0.30, 0.74,
        ),
        BilateralMilestone(
            "BI-2020Q2", "2020Q2", "疫情断链期美方全面封锁华为芯片，中方加速国产替代", False,
            6.0, 24.0, 0.58, 0.48, 0.46, 0.42, 0.64, 0.82, 0.56, 0.48, 0.46,
            True, True, 0.34, 1, 1, 0.86, 0.22, 0.68, 0.26,
        ),
        BilateralMilestone(
            "BI-2022Q3", "2022Q3", "中期选举前美国签署芯片法案与1007禁令，中方加码备胎", False,
            3.0, 3.0, 0.68, 0.46, 0.44, 0.44, 0.68, 0.84, 0.76, 0.68, 0.36,
            True, True, 0.30, 1, 1, 0.86, 0.22, 0.72, 0.26,
        ),
        BilateralMilestone(
            "BI-2023Q2", "2023Q2", "美高利率承压+中疫后拼经济，布林肯/耶伦访华重启对话", False,
            17.0, 48.0, 0.48, 0.58, 0.26, 0.52, 0.66, 0.85, 0.68, 0.66, 0.32,
            False, False, -0.20, 0, 0, 0.38, 0.66, 0.28, 0.72,
        ),
        BilateralMilestone(
            "BI-2023Q4", "2023Q4", "旧金山元首会晤稳住底线，中方同步扩大单边免签", False,
            11.0, 42.0, 0.42, 0.62, 0.20, 0.56, 0.64, 0.85, 0.68, 0.68, 0.34,
            False, False, -0.24, 0, 0, 0.36, 0.72, 0.24, 0.78,
        ),
        # --- STRICT OUT-OF-SAMPLE BLIND TEST SPLIT: 2024Q2 - 2025Q4 (4 milestones) ---
        BilateralMilestone(
            "BI-2024Q2", "2024Q2", "大选年美方对华电动车加征100%关税，中方定向反制与托底", True,
            5.0, 36.0, 0.36, 0.66, 0.14, 0.60, 0.62, 0.86, 0.72, 0.66, 0.40,
            True, False, 0.26, 1, 1, 0.82, 0.26, 0.62, 0.42,
        ),
        BilateralMilestone(
            "BI-2025Q1", "2025Q1", "美方启动新一轮关税与科技审查，中方对等关税+关键金属管制", True,
            20.0, 27.0, 0.38, 0.66, 0.20, 0.58, 0.60, 0.87, 0.70, 0.54, 0.42,
            True, True, 0.28, 1, 1, 0.84, 0.24, 0.78, 0.30,
        ),
        BilateralMilestone(
            "BI-2025Q2", "2025Q2", "三位数对等关税撞线，中方拧紧重稀土与磁材出口反制", True,
            17.0, 24.0, 0.42, 0.68, 0.32, 0.50, 0.62, 0.88, 0.70, 0.56, 0.40,
            True, True, 0.38, 1, 1, 0.92, 0.16, 0.90, 0.24,
        ),
        BilateralMilestone(
            "BI-2025Q4", "2025Q4", "稀土断链与选民成本反噬，双方达成釜山框架阶段休战", True,
            11.0, 18.0, 0.46, 0.68, 0.26, 0.46, 0.62, 0.88, 0.70, 0.50, 0.36,
            False, False, -0.28, 0, 0, 0.34, 0.76, 0.30, 0.78,
        ),
    ]


def replay_bilateral_history(
    chn: TraitParameters,
    usa: TraitParameters,
    pool_w: PoolCouplingWeights,
    milestones: List[BilateralMilestone],
) -> Dict[str, Any]:
    """Chronologically replay bilateral milestones with dynamic GlobalPools carryover."""
    pools = GlobalPools(
        usd_liquidity_tightness=0.50,
        critical_minerals_pain=0.28,
        global_trade_demand=0.60,
        east_asia_tension=0.45,
    )
    cn_theories = {"v1_base_ocean", "v2_econ_scarcity_signaling", "v3_rival_asymmetry", "v4_global_financial_cycle"}

    rows: List[Dict[str, Any]] = []
    for m in milestones:
        # Inject milestone's exogenous tension pulse (or summit thaw) into shared tension field
        step_tension = _clamp(pools.east_asia_tension + m.external_escalation_pulse, 0.15, 0.96)
        # When a summit thaw occurs without trauma, blowback/bargaining window becomes salient
        us_blowback = _clamp(
            0.55 * pools.critical_minerals_pain
            + 0.35 * m.us_asset_drag
            + (0.28 if m.external_escalation_pulse < -0.15 else 0.0),
            0.10,
            0.92,
        )

        us_env = EnvironmentState(
            external_shock=round(_clamp(0.65 * step_tension + 0.35 * (0.75 if m.us_trauma else 0.35)), 4),
            proxy_stress=round(_clamp(0.45 * m.us_misery + 0.30 * m.us_asset_drag + 0.25 * m.us_fiscal_tight), 4),
            months_to_cycle_node=m.us_months_to_election,
            trauma_trigger=m.us_trauma,
            misery_index=m.us_misery,
            debt_service_ratio=0.48,
            fiscal_tightness=m.us_fiscal_tight,
            asset_wealth_drag=m.us_asset_drag,
            real_cushion=m.us_real_cushion,
            rival_name="CHN (ISTJ)",
            rival_power_ratio=1.10,
            rival_pain=round(us_blowback, 4),
            global_liquidity_squeeze=pools.usd_liquidity_tightness,
        )
        us_prob, us_4d, _ = predict_usa_entp_response(usa, us_env, use_dynamic_hijack=True)
        us_tariff = us_4d["external_counterstrike"]
        us_deal = us_4d["tactical_openness"]

        # CHN observes USA's live move + GlobalPools
        cn_ext = _clamp((1.0 - pool_w.us_pressure_pass_through) * step_tension + pool_w.us_pressure_pass_through * us_tariff)
        cn_rival_pain = _clamp(
            0.50 * us_deal
            + 0.35 * pools.critical_minerals_pain
            + (0.20 if m.external_escalation_pulse < -0.15 else 0.0)
        )
        cn_env = EnvironmentState(
            external_shock=round(cn_ext, 4),
            proxy_stress=round(_clamp(0.38 * m.cn_misery + 0.32 * m.cn_dsr + 0.30 * m.cn_fiscal_tight), 4),
            months_to_cycle_node=m.cn_months_to_cycle,
            trauma_trigger=m.cn_trauma,
            misery_index=m.cn_misery,
            debt_service_ratio=m.cn_dsr,
            fiscal_tightness=m.cn_fiscal_tight,
            asset_wealth_drag=m.cn_asset_drag,
            real_cushion=m.cn_real_cushion,
            rival_name="USA (ENTP)",
            rival_power_ratio=0.92,
            rival_pain=round(cn_rival_pain, 4),
            global_liquidity_squeeze=pools.usd_liquidity_tightness,
        )
        cn_prob, cn_4d, _ = predict_multidimensional_response(
            chn, cn_env, active_theories=cn_theories, use_dynamic_hijack=True
        )
        cn_counter = cn_4d["external_counterstrike"]
        cn_open = cn_4d["tactical_openness"]

        us_brier = (us_prob - m.us_actual) ** 2
        cn_brier = (cn_prob - m.cn_actual) ** 2
        joint_brier = 0.5 * (us_brier + cn_brier)
        us_rmse = math.sqrt(0.5 * ((us_tariff - m.us_actual_tariff) ** 2 + (us_deal - m.us_actual_deal) ** 2))
        cn_rmse = math.sqrt(0.5 * ((cn_counter - m.cn_actual_counter) ** 2 + (cn_open - m.cn_actual_open) ** 2))
        joint_rmse = 0.5 * (us_rmse + cn_rmse)

        us_hit = (us_prob >= 0.5) == (m.us_actual == 1)
        cn_hit = (cn_prob >= 0.5) == (m.cn_actual == 1)

        rows.append(
            {
                "milestone_id": m.milestone_id,
                "label": m.label,
                "title": m.title,
                "is_oos": m.is_oos,
                "us_actual": m.us_actual,
                "cn_actual": m.cn_actual,
                "us_prob": round(us_prob, 4),
                "cn_prob": round(cn_prob, 4),
                "us_err": round(us_prob - m.us_actual, 4),
                "cn_err": round(cn_prob - m.cn_actual, 4),
                "us_brier": round(us_brier, 4),
                "cn_brier": round(cn_brier, 4),
                "joint_brier": round(joint_brier, 4),
                "joint_rmse": round(joint_rmse, 4),
                "us_hit": us_hit,
                "cn_hit": cn_hit,
                "both_hit": us_hit and cn_hit,
                "pools_before": asdict(pools),
                "us_actions": {"tariff": round(us_tariff, 3), "deal": round(us_deal, 3)},
                "cn_actions": {"counter": round(cn_counter, 3), "open": round(cn_open, 3)},
            }
        )

        # Carry over GlobalPools dynamically into next historical milestone!
        new_minerals = _clamp(
            0.58 * pools.critical_minerals_pain
            + pool_w.minerals_pass_through * cn_counter
            + 0.14 * us_tariff
            - 0.22 * cn_open
            - 0.14 * us_deal
            + 0.06,
            0.12,
            0.96,
        )
        new_usd_tight = _clamp(
            0.65 * pools.usd_liquidity_tightness
            + 0.25 * m.us_misery
            + 0.15 * m.us_fiscal_tight
            - 0.18 * m.us_asset_drag,
            0.15,
            0.95,
        )
        truce_cool = pool_w.truce_cooling_gain if (us_deal > 0.55 and cn_open > 0.52) else 0.0
        new_tension = _clamp(
            0.65 * step_tension
            + 0.20 * us_tariff
            + 0.18 * cn_counter
            - 0.15 * us_deal
            - 0.12 * cn_open
            - truce_cool
            + 0.04,
            0.18,
            0.96,
        )
        new_demand = _clamp(
            0.70 * pools.global_trade_demand
            + 0.16 * us_deal
            + 0.16 * cn_open
            - 0.18 * us_tariff
            - 0.14 * cn_counter
            + 0.08,
            0.18,
            0.90,
        )
        pools = GlobalPools(
            usd_liquidity_tightness=round(new_usd_tight, 4),
            critical_minerals_pain=round(new_minerals, 4),
            global_trade_demand=round(new_demand, 4),
            east_asia_tension=round(new_tension, 4),
        )

    def _agg(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(subset))
        return {
            "count": len(subset),
            "us_brier": round(sum(r["us_brier"] for r in subset) / n, 4),
            "cn_brier": round(sum(r["cn_brier"] for r in subset) / n, 4),
            "joint_brier": round(sum(r["joint_brier"] for r in subset) / n, 4),
            "joint_rmse": round(sum(r["joint_rmse"] for r in subset) / n, 4),
            "us_accuracy": round(sum(1 for r in subset if r["us_hit"]) / n, 4),
            "cn_accuracy": round(sum(1 for r in subset if r["cn_hit"]) / n, 4),
            "both_accuracy": round(sum(1 for r in subset if r["both_hit"]) / n, 4),
        }

    train_rows = [r for r in rows if not r["is_oos"]]
    oos_rows = [r for r in rows if r["is_oos"]]
    return {
        "train_metrics": _agg(train_rows),
        "oos_metrics": _agg(oos_rows),
        "all_metrics": _agg(rows),
        "rows": rows,
    }


def run_bilateral_backtest_and_calibration() -> Dict[str, Any]:
    """Run 2018-2025 bilateral replay, Layer-2 pool + Layer-3 error-weighted calibration, and 2024-2025 OOS test."""
    milestones = get_bilateral_2018_2025_milestones()
    train_ms = [m for m in milestones if not m.is_oos]

    chn_base, usa_base = _calibrated_traits_pair()
    pool_base = PoolCouplingWeights()

    # 1. Pre-calibration baseline replay across full 2018-2025
    before_rep = replay_bilateral_history(chn_base, usa_base, pool_base, milestones)

    # 2. Layer 2 (Onion-Peeling): Calibrate GlobalPools coupling strictly on 2018-2023 training split
    best_pool = PoolCouplingWeights(**pool_base.__dict__)
    best_l2_loss = float("inf")
    for mp in (0.36, 0.46, 0.58):
        for up in (0.45, 0.55, 0.68):
            for tc in (0.18, 0.26, 0.34):
                cand_p = PoolCouplingWeights(mp, up, tc)
                tr = replay_bilateral_history(chn_base, usa_base, cand_p, train_ms)["train_metrics"]
                loss = tr["joint_brier"] + 0.35 * (tr["joint_rmse"] ** 2)
                if loss < best_l2_loss:
                    best_l2_loss = loss
                    best_pool = cand_p

    # 3. Layer 3 (Error-Weighted Bilateral Personality Refinement, strictly <=10% cap, strictly on 2018-2023!)
    #    Episodes with larger historical error carry higher adjustment weight: w_i = 1.0 + 2.0 * |err_i|
    l2_train_rows = replay_bilateral_history(chn_base, usa_base, best_pool, train_ms)["rows"]

    def _weighted_bias(rows: List[Dict[str, Any]], err_key: str) -> float:
        num = sum((1.0 + 2.0 * abs(r[err_key])) * r[err_key] for r in rows)
        den = sum(1.0 + 2.0 * abs(r[err_key]) for r in rows)
        return num / max(1e-6, den)

    us_bias = _weighted_bias(l2_train_rows, "us_err")  # >0 means US over-predicted hardline
    cn_bias = _weighted_bias(l2_train_rows, "cn_err")  # >0 means CHN over-predicted hardline

    chn_cal = chn_base.copy()
    usa_cal = usa_base.copy()
    trait_adjustments: List[Dict[str, Any]] = []

    # Apply directional error-weighted Bayesian step (capped <=10%) to each country separately,
    # keeping only adjustments that strictly improve training weighted loss!
    def _try_country_nudge(
        target: TraitParameters,
        country: str,
        bias: float,
        updates: List[Tuple[str, float]],
    ) -> TraitParameters:
        cur_t = target.copy()
        cur_score = replay_bilateral_history(
            cur_t if country == "CHN" else chn_cal,
            cur_t if country == "USA" else usa_cal,
            best_pool,
            train_ms,
        )["train_metrics"]
        cur_loss = cur_score["cn_brier" if country == "CHN" else "us_brier"] + 0.30 * (cur_score["joint_rmse"] ** 2)

        for pname, step_dir in updates:
            old_val = getattr(cur_t, pname)
            raw_delta = step_dir * bias * 0.45
            cand_val = round(_cap_delta(old_val, raw_delta, max_ratio=0.10, low=0.15, high=0.96), 4)
            trial = cur_t.copy()
            setattr(trial, pname, cand_val)
            sc = replay_bilateral_history(
                trial if country == "CHN" else chn_cal,
                trial if country == "USA" else usa_cal,
                best_pool,
                train_ms,
            )["train_metrics"]
            loss = sc["cn_brier" if country == "CHN" else "us_brier"] + 0.30 * (sc["joint_rmse"] ** 2)
            if loss < cur_loss - 0.0005 and abs(cand_val - old_val) > 1e-4:
                cur_t = trial
                cur_loss = loss
                trait_adjustments.append(
                    {
                        "country": country,
                        "parameter": pname,
                        "before": old_val,
                        "after": cand_val,
                        "error_weighted_bias": round(bias, 4),
                        "status": "ERROR-WEIGHTED ADJUSTED (<=10%)",
                    }
                )
            else:
                trait_adjustments.append(
                    {
                        "country": country,
                        "parameter": pname,
                        "before": old_val,
                        "after": old_val,
                        "error_weighted_bias": round(bias, 4),
                        "status": "CONFIRMED STABLE",
                    }
                )
        return cur_t

    # If bias > 0 (too hardline), lift O / A and lower N / gamma; if bias < 0 (too soft), reverse
    chn_cal = _try_country_nudge(
        chn_base, "CHN", cn_bias,
        [("openness", +1.0), ("neuroticism", -1.0), ("gamma_external", -1.0)],
    )
    usa_cal = _try_country_nudge(
        usa_base, "USA", us_bias,
        [("agreeableness", +1.0), ("neuroticism", -1.0), ("gamma_external", -1.0)],
    )

    # 4. Strict Out-of-Sample Evaluation on 2024-2025 (unseen during calibration!)
    after_rep = replay_bilateral_history(chn_cal, usa_cal, best_pool, milestones)

    return {
        "train_split": "2018Q2–2023Q4 (8 个双边里程碑)",
        "oos_split": "2024Q2–2025Q4 (4 个严格样本外盲测里程碑)",
        "before_calibration": {
            "train": before_rep["train_metrics"],
            "oos": before_rep["oos_metrics"],
            "all": before_rep["all_metrics"],
        },
        "after_calibration": {
            "train": after_rep["train_metrics"],
            "oos": after_rep["oos_metrics"],
            "all": after_rep["all_metrics"],
        },
        "pool_coupling_before": asdict(pool_base),
        "pool_coupling_calibrated": asdict(best_pool),
        "error_weighted_bias": {"usa_train_bias": round(us_bias, 4), "chn_train_bias": round(cn_bias, 4)},
        "trait_adjustments": trait_adjustments,
        "calibrated_chn": chn_cal,
        "calibrated_usa": usa_cal,
        "milestone_scorecard": after_rep["rows"],
    }


if __name__ == "__main__":
    rep = run_bilateral_backtest_and_calibration()
    bf, af = rep["before_calibration"], rep["after_calibration"]
    print("=== 2018–2025 中美双脑联动真实历史回放与误差加权校准 ===")
    print(f"训练集 ({rep['train_split']}):")
    print(
        f"  校准前: 联合Brier={bf['train']['joint_brier']:.4f} (美={bf['train']['us_brier']:.4f}, 中={bf['train']['cn_brier']:.4f}) | "
        f"动作RMSE={bf['train']['joint_rmse']:.4f} | 双边同中={bf['train']['both_accuracy']:.1%}"
    )
    print(
        f"  校准后: 联合Brier={af['train']['joint_brier']:.4f} (美={af['train']['us_brier']:.4f}, 中={af['train']['cn_brier']:.4f}) | "
        f"动作RMSE={af['train']['joint_rmse']:.4f} | 双边同中={af['train']['both_accuracy']:.1%}"
    )
    print(f"\n严格样本外盲测 ({rep['oos_split']}，训练期完全不可见):")
    print(
        f"  校准前: 联合Brier={bf['oos']['joint_brier']:.4f} (美={bf['oos']['us_brier']:.4f}, 中={bf['oos']['cn_brier']:.4f}) | "
        f"动作RMSE={bf['oos']['joint_rmse']:.4f} | 双边同中={bf['oos']['both_accuracy']:.1%}"
    )
    print(
        f"  校准后: 联合Brier={af['oos']['joint_brier']:.4f} (美={af['oos']['us_brier']:.4f}, 中={af['oos']['cn_brier']:.4f}) | "
        f"动作RMSE={af['oos']['joint_rmse']:.4f} | 双边同中={af['oos']['both_accuracy']:.1%}"
    )
    print(f"\nLayer 2 共享物理池耦合校准: {rep['pool_coupling_before']} → {rep['pool_coupling_calibrated']}")
    print("Layer 3 误差加权两国性格参数调整 (<=10% 上限):")
    for t in rep["trait_adjustments"]:
        print(f"  [{t['country']}] {t['parameter']:16s}: {t['before']:.4f} → {t['after']:.4f} | {t['status']}")
    print("-" * 116)
    for r in rep["milestone_scorecard"]:
        split = "[OOS盲测]" if r["is_oos"] else "[训练集 ] "
        hit = "BOTH HIT" if r["both_hit"] else f"U:{'✓' if r['us_hit'] else '✗'} C:{'✓' if r['cn_hit'] else '✗'}"
        print(
            f"{r['milestone_id']:9s} {split} | 实际(美{r['us_actual']},中{r['cn_actual']}) "
            f"预测(美{r['us_prob']:.2f},中{r['cn_prob']:.2f}) {hit:8s} | Brier={r['joint_brier']:.3f} | {r['title']}"
        )
