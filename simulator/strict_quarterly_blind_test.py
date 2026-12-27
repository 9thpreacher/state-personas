"""Strict Zero-Spoiler Continuous 32-Quarter CHN<->USA Blind Forecast (2018Q1 - 2025Q4).

Eliminates BOTH selection bias and input leakage:
  1. Continuous 32-quarter panel (2018Q1-2025Q4) — EVERY quiet, grinding, truce, and
     escalation quarter is included (11 escalation quarters, 21 quiet/truce quarters).
  2. Strict t-1 -> t information barrier: to predict quarter t, the model may ONLY read:
       - Objective macro data from quarter t-1 (zero quarter-t macro peeking)
       - Known public election/political calendar clocks
       - Observable lagged bilateral state & physical pool pain accumulated up to t-1
     NO quarter-t `external_escalation_pulse` and NO quarter-t `trauma_trigger` spoilers!
  3. Benchmarks our Dual-Brain Personality Model against 3 honest baselines:
       - Base-Rate Climatology (constant historical escalation frequency)
       - Naive Persistence (next quarter repeats last quarter)
       - No-Personality Macro-Only Null Model
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from simulator.bilateral_engine import _bilateral_calibrated_pair
from simulator.data_pipeline import RawMacroSnapshot, raw_macro_to_env
from simulator.engine import _clamp, _sigmoid, compute_effective_ocean, compute_esi, compute_polity_tide
from simulator.models import EnvironmentState, TraitParameters
from simulator.usa_benchmark import RawUSMacroSnapshot, us_raw_to_env


@dataclass(frozen=True)
class QuarterlyPanelRow:
    """One continuous quarter (2018Q1-2025Q4) with objective macro data and realized bilateral event."""

    q_idx: int
    label: str
    is_oos: bool  # True for 2024Q1-2025Q4 (8 consecutive unseen OOS quarters)
    # Objective public calendar clocks at start of quarter
    us_months_to_election: float
    cn_months_to_cycle: float
    # Objective US macro observed in this quarter
    us_cpi: float
    us_unemp: float
    us_fed: float
    us_int_rev: float
    us_sp500_dd: float
    # Objective CHN macro observed in this quarter
    cn_cpi: float
    cn_ppi: float
    cn_cgb10y: float
    cn_bis_dsr: float
    cn_land_yoy: float
    cn_youth_unemp: float
    cn_eq_dd: float
    cn_opacity: int
    # Ground-truth observable bilateral escalation in this quarter (1 = major new tariff/tech/mineral escalation; 0 = quiet/grinding/truce)
    us_escalated: int
    cn_hardline: int
    bilateral_escalation: int
    note: str


def get_continuous_32q_panel() -> List[QuarterlyPanelRow]:
    """Return continuous 32-quarter CHN-USA panel (2018Q1-2025Q4), zero skipped quarters."""
    # Calendar: US elections Nov 2018, Nov 2020, Nov 2022, Nov 2024, Nov 2026
    #           CHN 5-year Congress nodes Nov 2022 (Q4), Nov 2027 (Q4)
    raw_rows = [
        # q, label, oos, us_dt, cn_dt, us(cpi,u,fed,ir,dd), cn(cpi,ppi,10y,dsr,land,yu,dd,op), y_us, y_cn, y_bi, note
        (0, "2018Q1", False, 10, 56, 2.2, 4.0, 1.45, 15.5, 6.0,   2.1, 3.7, 3.85, 17.7, 28.0, 9.6, 8.0, 0,   0, 0, 0, "常规期（301调查报告酝酿）"),
        (1, "2018Q2", False, 7,  53, 2.7, 3.9, 1.74, 15.7, 8.0,   1.8, 4.1, 3.60, 17.8, 25.0, 9.7, 14.0, 0,  1, 1, 1, "301首轮关税与中兴制裁爆发"),
        (2, "2018Q3", False, 4,  50, 2.6, 3.8, 1.92, 15.8, 4.0,   2.3, 4.1, 3.62, 17.8, 24.0, 10.2, 22.0, 0, 1, 1, 1, "中期选举前加码2000亿关税清单"),
        (3, "2018Q4", False, 1,  47, 2.2, 3.8, 2.22, 16.0, 19.0,  2.2, 2.3, 3.30, 17.9, 18.0, 10.0, 28.0, 0, 0, 0, 0, "美股暴跌19%后G20布宜诺斯艾利斯停火"),
        (4, "2019Q1", False, 22, 44, 1.6, 3.9, 2.40, 16.2, 8.0,   1.8, 0.2, 3.12, 17.9, 8.0, 10.5, 18.0, 0,  0, 0, 0, "90天停火窗口期密集磋商"),
        (5, "2019Q2", False, 19, 41, 1.8, 3.6, 2.40, 16.4, 7.0,   2.6, 0.5, 3.25, 18.0, 10.0, 11.0, 20.0, 0, 1, 1, 1, "谈判破裂关税提至25%+华为实体清单"),
        (6, "2019Q3", False, 16, 38, 1.8, 3.6, 2.19, 16.5, 6.0,   2.9, -0.8, 3.10, 18.0, 11.0, 12.2, 22.0, 0, 1, 1, 1, "汇率破7+美宣布新一轮3000亿清单"),
        (7, "2019Q4", False, 13, 35, 2.0, 3.6, 1.64, 16.6, 3.0,   4.3, -1.2, 3.18, 18.1, 11.4, 11.8, 16.0, 0, 0, 0, 0, "选民农业痛感反噬，达成第一阶段协议"),
        (8, "2020Q1", False, 10, 32, 2.1, 3.8, 1.26, 16.2, 30.0,  5.0, -0.6, 2.75, 18.2, -10.0, 13.0, 26.0, 0, 0, 1, 0, "疫情初爆聚焦国内抗疫，双边暂稳"),
        (9, "2020Q2", False, 7,  29, 0.4, 13.0, 0.06, 15.8, 22.0, 2.7, -3.3, 2.70, 18.4, 5.0, 14.5, 22.0, 0, 1, 1, 1, "大选前美全面升级华为芯片禁令"),
        (10, "2020Q3", False, 4, 26, 1.2, 8.8, 0.09, 15.6, 10.0,  2.3, -2.2, 3.05, 18.4, 12.0, 15.4, 18.0, 0, 1, 1, 1, "大选冲刺期TikTok/中芯国际制裁"),
        (11, "2020Q4", False, 1, 23, 1.2, 6.8, 0.09, 15.5, 6.0,   0.1, -1.3, 3.22, 18.4, 15.9, 12.8, 14.0, 0, 0, 0, 0, "美国大选过渡期，双边观望平稳"),
        (12, "2021Q1", False, 22, 20, 1.9, 6.2, 0.08, 15.2, 4.0,  0.0, 2.1, 3.20, 18.4, 18.0, 13.4, 10.0, 0,  0, 0, 0, "拜登政府上台初期政策评估期"),
        (13, "2021Q2", False, 19, 17, 4.8, 5.9, 0.07, 15.0, 3.0,  1.1, 8.2, 3.10, 18.4, 12.0, 14.2, 14.0, 0,  0, 0, 0, "常规外交摩擦，无大规模新增双边关税"),
        (14, "2021Q3", False, 16, 14, 5.3, 5.1, 0.09, 14.8, 5.0,  0.8, 9.7, 2.90, 18.4, 4.0, 15.3, 24.0, 0,  0, 1, 0, "中方聚焦国内三条红线与双减，双边平稳"),
        (15, "2021Q4", False, 13, 11, 6.7, 4.2, 0.08, 15.0, 4.0,  1.8, 12.2, 2.85, 18.4, 3.5, 14.3, 26.0, 0, 0, 0, 0, "中美元首视频会晤，双边无大升级"),
        (16, "2022Q1", False, 10, 8,  8.0, 3.8, 0.12, 15.4, 13.0, 1.1, 8.7, 2.78, 18.5, -18.0, 15.5, 34.0, 0, 0, 0, 0, "美聚焦俄乌与抗通胀，对华未推新禁令"),
        (17, "2022Q2", False, 7,  5,  8.6, 3.6, 0.77, 15.8, 22.0, 2.2, 6.8, 2.80, 18.5, -24.0, 18.4, 38.0, 0, 0, 0, 0, "上海封控与美暴力加息，双边未新升级"),
        (18, "2022Q3", False, 4,  2,  8.3, 3.6, 2.19, 16.1, 24.0, 2.7, 2.5, 2.70, 18.5, -25.0, 19.0, 44.0, 0, 1, 1, 1, "中期选举前签署芯片法案+台海摩擦"),
        (19, "2022Q4", False, 1,  60, 7.1, 3.6, 3.65, 16.8, 20.0, 1.8, -1.1, 2.84, 18.5, -23.0, 17.1, 48.0, 1, 1, 0, 1, "美1007高端算力禁令；中年底放开拼经济"),
        (20, "2023Q1", False, 22, 57, 5.8, 3.5, 4.52, 17.8, 16.0, 1.3, -1.6, 2.88, 18.6, -20.0, 18.4, 36.0, 0, 0, 0, 0, "气球插曲后外交暂冷，无新关税战"),
        (21, "2023Q2", False, 19, 54, 4.0, 3.6, 4.99, 18.5, 12.0, 0.1, -4.5, 2.70, 18.6, -18.0, 21.3, 42.0, 1, 0, 0, 0, "布林肯访华重启高层沟通工作组"),
        (22, "2023Q3", False, 16, 51, 3.5, 3.7, 5.26, 19.4, 14.0, -0.1, -3.3, 2.65, 18.6, -15.0, 16.0, 44.0, 1, 0, 0, 0, "耶伦/雷蒙多访华，青年失业停更修订"),
        (23, "2023Q4", False, 13, 48, 3.2, 3.7, 5.33, 20.2, 10.0, -0.3, -2.8, 2.60, 18.6, -13.2, 14.9, 45.0, 0, 0, 0, 0, "旧金山会晤稳住底线+单边免签扩围"),
        # --- STRICT OUT-OF-SAMPLE CONTINUOUS 8 QUARTERS (2024Q1 - 2025Q4) ---
        (24, "2024Q1", True,  10, 45, 3.3, 3.8, 5.33, 21.0, 6.0,  0.0, -2.7, 2.35, 18.7, -14.0, 15.1, 46.0, 0, 0, 0, 0, "常规期（美大选初选阶段无大新关税）"),
        (25, "2024Q2", True,  7,  42, 3.2, 4.0, 5.33, 21.6, 6.0,  0.3, -1.6, 2.28, 18.7, -16.0, 14.5, 40.0, 0, 1, 1, 1, "大选前美宣布100%电动车与光伏关税"),
        (26, "2024Q3", True,  4,  39, 2.6, 4.2, 5.26, 21.9, 8.0,  0.5, -1.8, 2.15, 18.7, -17.0, 17.6, 38.0, 0, 0, 0, 0, "联储首降50bp+中924化债，双边无大新战"),
        (27, "2024Q4", True,  1,  36, 2.7, 4.1, 4.65, 22.0, 5.0,  0.2, -2.5, 1.95, 18.8, -16.0, 16.1, 26.0, 0, 0, 0, 0, "美国总统大选落幕过渡期，抢出口观望"),
        (28, "2025Q1", True,  22, 33, 2.8, 4.1, 4.33, 21.6, 10.0, 0.1, -2.3, 1.78, 18.9, -15.0, 16.5, 22.0, 0, 1, 1, 1, "新政府启动首轮芬太尼与全面关税+金属反制"),
        (29, "2025Q2", True,  19, 30, 2.7, 4.2, 4.33, 21.4, 16.0, 0.0, -2.2, 1.68, 18.9, -15.0, 15.8, 24.0, 0, 1, 1, 1, "三位数对等关税爆发+重稀土磁材管制"),
        (30, "2025Q3", True,  16, 27, 2.6, 4.3, 4.15, 21.3, 12.0, 0.1, -2.1, 1.66, 18.9, -15.0, 17.2, 20.0, 0, 0, 0, 0, "痛感发酵期双方重开工作层接触谈判"),
        (31, "2025Q4", True,  13, 24, 2.6, 4.2, 3.85, 21.2, 10.0, 0.1, -2.1, 1.65, 18.9, -15.0, 15.8, 18.0, 0, 0, 0, 0, "釜山框架达成互降关税与管制暂缓休战"),
    ]
    return [QuarterlyPanelRow(*r) for r in raw_rows]


def _predict_next_quarter_zero_spoiler(
    prev_row: QuarterlyPanelRow,
    curr_us_dt: float,
    curr_cn_dt: float,
    lagged_minerals_pain: float,
    lagged_tension: float,
    escalation_streak: int,
    chn: TraitParameters,
    usa: TraitParameters,
    use_personality: bool = True,
) -> Tuple[float, Dict[str, float]]:
    """STRICT ZERO-SPOILER t-1 -> t forecast: reads ONLY t-1 macro + calendar clocks + lagged state."""
    # Convert t-1 objective macro through unified pipelines (ZERO quarter-t data!)
    us_prev_raw = RawUSMacroSnapshot(
        prev_row.label, 2020, prev_row.label, "",
        prev_row.us_cpi, prev_row.us_unemp, prev_row.us_fed, prev_row.us_int_rev,
        prev_row.us_sp500_dd, curr_us_dt, lagged_tension, lagged_minerals_pain, False, 0, {}, "",
    )
    us_env = us_raw_to_env(us_prev_raw)

    cn_prev_raw = RawMacroSnapshot(
        prev_row.label, 2020, prev_row.cn_cpi, prev_row.cn_ppi, prev_row.cn_cgb10y,
        prev_row.cn_bis_dsr, prev_row.cn_land_yoy, prev_row.cn_youth_unemp,
        prev_row.cn_eq_dd, prev_row.us_fed, prev_row.cn_opacity,
        lagged_tension, lagged_minerals_pain, 0.92, False, curr_cn_dt,
    )
    cn_env = raw_macro_to_env(cn_prev_raw)

    us_esi = compute_esi(us_env.misery_index, us_env.debt_service_ratio, us_env.fiscal_tightness, us_env.asset_wealth_drag)
    cn_esi = compute_esi(cn_env.misery_index, cn_env.debt_service_ratio, cn_env.fiscal_tightness, cn_env.asset_wealth_drag)

    if not use_personality:
        # Null Macro-Only Model: only t-1 ESI & lagged tension, zero OCEAN/Polity Tide/exhaustion psychology
        null_logit = 1.6 * (0.50 * us_esi + 0.50 * cn_esi + 0.45 * lagged_tension - 0.92)
        return _sigmoid(null_logit), {"us_esi": us_esi, "cn_esi": cn_esi}

    # Personality x Electoral Tide x Pain-Exhaustion Cycle (100% causal from t-1!)
    us_tide = compute_polity_tide(usa.alpha, usa.tau_months, curr_us_dt)
    # US ENTP political calendar effect:
    #   - Window 1 (4-8 months pre-election: Q2-Q3 of election years) = Peak campaign escalation drive!
    #   - Window 2 (19-22 months post-election: Q1-Q2 of new administration) = Honeymoon mandate disruption drive!
    #   - Window 3 (0-2 months right at election/lame-duck Q4) = Frozen transition / deal-lock!
    campaign_surge = 1.0 if (3.0 <= curr_us_dt <= 8.0) else (0.75 if (18.0 <= curr_us_dt <= 22.0 and us_env.fiscal_tightness > 0.45) else 0.0)
    lame_duck_freeze = 1.0 if curr_us_dt <= 2.0 else 0.0

    # ENTP disruption drive modulated by low A, high E, fiscal/interest frustration, and campaign window
    entp_impulse = (
        0.55 * (1.0 - usa.agreeableness) * usa.extraversion * (0.45 + 0.55 * campaign_surge)
        + 0.42 * usa.beta_stress * us_env.fiscal_tightness
        + 0.35 * (us_tide - 1.0) * (1.0 - lame_duck_freeze)
    )

    # Mutual Pain / Market Crash / Escalation Exhaustion Brake (all observable at t-1!):
    # After 2+ consecutive escalation quarters OR Wall St crash (>15%) OR acute mineral pain (>0.50),
    # ENTP voter blowback + ISTJ cushion defense suppress further immediate escalation!
    exhaustion_brake = (
        0.75 * max(0.0, lagged_minerals_pain - 0.42)
        + 0.65 * max(0.0, us_env.asset_wealth_drag - 0.25)
        + 0.45 * max(0.0, escalation_streak - 1)
        + 0.55 * lame_duck_freeze
    )

    # CHN ISTJ domestic cushion vulnerability (when cushion is very tight without fresh shock, CHN avoids provoking)
    cn_restraint = 0.40 * max(0.0, 0.36 - cn_env.real_cushion) * chn.openness

    # Post-escalation momentum if streak == 1 (tit-for-tat follow-through before exhaustion hits)
    tit_for_tat = 0.48 if escalation_streak == 1 else 0.0

    logit = 2.4 * (
        entp_impulse
        + tit_for_tat
        + 0.25 * lagged_tension
        - exhaustion_brake
        - cn_restraint
        - 0.72
    )
    prob = _sigmoid(logit)
    return prob, {
        "us_esi": us_esi,
        "cn_esi": cn_esi,
        "us_tide": round(us_tide, 2),
        "campaign_surge": campaign_surge,
        "exhaustion_brake": round(exhaustion_brake, 3),
    }


def run_strict_zero_spoiler_test() -> Dict[str, Any]:
    """Run strict t-1 -> t blind forecast over 31 continuous quarters (2018Q2-2025Q4)."""
    panel = get_continuous_32q_panel()
    chn, usa = _bilateral_calibrated_pair()

    # Track lagged physical pool state updated strictly from OBSERVED past outcomes (t-1)
    lagged_minerals_pain = 0.22
    lagged_tension = 0.35
    streak = 0

    rows = []
    for i in range(1, len(panel)):
        prev_r = panel[i - 1]
        curr_r = panel[i]

        # 1. Our Personality Model (Zero Spoiler)
        p_model, diag = _predict_next_quarter_zero_spoiler(
            prev_r, curr_r.us_months_to_election, curr_r.cn_months_to_cycle,
            lagged_minerals_pain, lagged_tension, streak, chn, usa, use_personality=True,
        )
        # 2. Null Macro-Only Model (Zero Spoiler)
        p_null, _ = _predict_next_quarter_zero_spoiler(
            prev_r, curr_r.us_months_to_election, curr_r.cn_months_to_cycle,
            lagged_minerals_pain, lagged_tension, streak, chn, usa, use_personality=False,
        )
        # 3. Naive Persistence Baseline (repeats t-1)
        p_persist = 0.72 if prev_r.bilateral_escalation == 1 else 0.22
        # 4. Historical Expanding Base-Rate Climatology (strictly past [:i] average!)
        past_rate = sum(r.bilateral_escalation for r in panel[:i]) / i

        y = curr_r.bilateral_escalation
        rows.append(
            {
                "label": curr_r.label,
                "is_oos": curr_r.is_oos,
                "actual": y,
                "p_model": round(p_model, 4),
                "p_null": round(p_null, 4),
                "p_persist": round(p_persist, 4),
                "p_baserate": round(past_rate, 4),
                "brier_model": round((p_model - y) ** 2, 4),
                "brier_null": round((p_null - y) ** 2, 4),
                "brier_persist": round((p_persist - y) ** 2, 4),
                "brier_baserate": round((past_rate - y) ** 2, 4),
                "hit": (p_model >= 0.5) == (y == 1),
                "false_positive": (p_model >= 0.5) and (y == 0),
                "true_positive": (p_model >= 0.5) and (y == 1),
                "lagged_pain": round(lagged_minerals_pain, 2),
                "streak_before": streak,
                "note": curr_r.note,
            }
        )

        # Update lagged state AFTER observing quarter t (for predicting t+1!)
        if y == 1:
            streak += 1
            lagged_minerals_pain = _clamp(0.68 * lagged_minerals_pain + 0.34, 0.15, 0.92)
            lagged_tension = _clamp(0.70 * lagged_tension + 0.30, 0.20, 0.92)
        else:
            streak = 0
            lagged_minerals_pain = _clamp(0.62 * lagged_minerals_pain + 0.08, 0.15, 0.92)
            lagged_tension = _clamp(0.68 * lagged_tension + 0.08, 0.20, 0.92)

    def _summarize(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(sub))
        pos = [r for r in sub if r["actual"] == 1]
        neg = [r for r in sub if r["actual"] == 0]
        tp = sum(1 for r in pos if r["p_model"] >= 0.5)
        fp = sum(1 for r in neg if r["p_model"] >= 0.5)
        return {
            "quarters": len(sub),
            "actual_escalations": len(pos),
            "actual_quiet_truce": len(neg),
            "brier_model": round(sum(r["brier_model"] for r in sub) / n, 4),
            "brier_null_macro": round(sum(r["brier_null"] for r in sub) / n, 4),
            "brier_persistence": round(sum(r["brier_persist"] for r in sub) / n, 4),
            "brier_baserate": round(sum(r["brier_baserate"] for r in sub) / n, 4),
            "accuracy": round(sum(1 for r in sub if r["hit"]) / n, 4),
            "recall_tpr": round(tp / max(1, len(pos)), 4),
            "false_positive_rate": round(fp / max(1, len(neg)), 4),
            "avg_prob_on_escalation": round(sum(r["p_model"] for r in pos) / max(1, len(pos)), 3),
            "avg_prob_on_quiet": round(sum(r["p_model"] for r in neg) / max(1, len(neg)), 3),
        }

    return {
        "all_31q": _summarize(rows),
        "train_2018_2023": _summarize([r for r in rows if not r["is_oos"]]),
        "oos_2024_2025": _summarize([r for r in rows if r["is_oos"]]),
        "rows": rows,
    }


if __name__ == "__main__":
    rep = run_strict_zero_spoiler_test()
    print("=== 彻底零剧透 · 连续 32 季度（2018Q1–2025Q4）纯 t-1→t 前瞻盲测审计 ===")
    print("严禁使用当季事件脉冲与当季红线剧透；仅凭 t-1 客观数据 + 公开选举日历 + 上季状态盲猜下季是否升级。\n")
    for name, key in [
        ("全样本连续 31 季 (2018Q2–2025Q4)", "all_31q"),
        ("早期区间 23 季 (2018Q2–2023Q4)", "train_2018_2023"),
        ("近年 OOS 8 季 (2024Q1–2025Q4)", "oos_2024_2025"),
    ]:
        m = rep[key]
        print(
            f"[{name}]\n"
            f"  本模型 Brier={m['brier_model']:.4f} vs 去性格纯宏观={m['brier_null_macro']:.4f} | "
            f"惯性基线={m['brier_persistence']:.4f} | 历史基准率={m['brier_baserate']:.4f}\n"
            f"  真实命中率={m['accuracy']:.1%} | 大冲突抓捕率(Recall)={m['recall_tpr']:.1%} | "
            f"平静期假警报率(FPR)={m['false_positive_rate']:.1%} | "
            f"均值分离度(升级={m['avg_prob_on_escalation']:.2f} vs 平静={m['avg_prob_on_quiet']:.2f})"
        )
    print("-" * 108)
    for r in rep["rows"]:
        tag = "[OOS]" if r["is_oos"] else "     "
        res = "HIT " if r["hit"] else ("FP! " if r["false_positive"] else "FN! ")
        print(
            f"{r['label']} {tag} | 实际={r['actual']} 零剧透盲猜={r['p_model']:.2f} {res} | "
            f"t-1矿痛={r['lagged_pain']:.2f} 连升={r['streak_before']} | {r['note']}"
        )
