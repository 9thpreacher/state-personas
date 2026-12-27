"""Phase 1 Core: Shared Global Physical Pools + CHN (ISTJ) <-> USA (ENTP) Dual-Brain Game Engine.

Eliminates the single-nation static black-box truce rule:
  - Both CHN (ISTJ) and USA (ENTP) run independent personality-economic brains every quarter
  - They interact strictly through 4 Shared Global Physical Pools (`GlobalPools`), built so
    Phase 2 (+ RUS/DEU/JPN) and Phase 3 (+ GBR/IND/SGP) plug into the exact same pool interface:
      1. usd_liquidity_tightness  (driven by USA inflation/Fed reaction -> hits CHN FX/capital)
      2. critical_minerals_pain   (driven by CHN rare-earth/supply counterstrike -> hits USA CPI/voters)
      3. global_trade_demand      (shrunk by bilateral tariffs/controls, lifted by mutual openness)
      4. east_asia_tension        (emergent geopolitical friction & trauma threshold field)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from simulator.engine import (
    _clamp,
    compute_esi,
    load_nation_card,
    predict_multidimensional_response,
)
from simulator.models import EnvironmentState, TraitParameters
from simulator.usa_verifier import predict_usa_entp_response


@dataclass
class GlobalPools:
    """Four universal physical pools mediating multi-nation coupling in O(N) complexity."""

    usd_liquidity_tightness: float = 0.56   # 0..1 Fed / USD capital drain
    critical_minerals_pain: float = 0.34    # 0..1 rare-earth / supply-chain inflation pain
    global_trade_demand: float = 0.54       # 0..1 global export & trade appetite
    east_asia_tension: float = 0.48         # 0..1 bilateral security & tariff confrontation field

    def copy(self) -> "GlobalPools":
        return GlobalPools(**self.__dict__)


@dataclass
class BilateralShock:
    """Optional external trigger injected into a specific quarter of the CHN-USA game."""

    quarter_idx: int
    us_blitz_boost: float = 0.0      # Sudden US tariff/tech containment surge
    us_trauma_trigger: bool = False  # E.g. sudden tech-lead Sputnik shock or security flashpoint
    cn_trauma_trigger: bool = False  # E.g. chip/sovereignty red-line breach
    global_recession_hit: float = 0.0  # Simultaneous Wall Street & global demand crash
    note: str = ""


def _calibrated_traits_pair() -> tuple[TraitParameters, TraitParameters]:
    chn = load_nation_card("CHN")
    chn.openness = 0.462
    chn.neuroticism = 0.648
    chn.scarcity_sensitivity = 0.585

    usa = load_nation_card("USA")
    usa.openness = 0.774
    usa.agreeableness = 0.324
    usa.neuroticism = 0.638
    usa.beta_stress = 0.902
    usa.gamma_external = 0.814
    return chn, usa


def _bilateral_calibrated_pair() -> tuple[TraitParameters, TraitParameters]:
    """Return CHN/USA traits after 2018-2023 bilateral error-weighted calibration (validated on 2024-2025 OOS)."""
    chn, usa = _calibrated_traits_pair()
    chn.openness = 0.5082
    chn.neuroticism = 0.5832
    usa.agreeableness = 0.3032
    usa.neuroticism = 0.6588
    usa.gamma_external = 0.8348
    return chn, usa


def run_chn_usa_bilateral_game(
    scenario: str = "baseline_election_wave",
    num_quarters: int = 20,
    custom_shocks: List[BilateralShock] | None = None,
) -> Dict[str, Any]:
    """Run an N-quarter emergent CHN (ISTJ) <-> USA (ENTP) closed-loop simulation via GlobalPools."""
    chn, usa = _bilateral_calibrated_pair()

    # Initial 2026Q1 Shared Global Pools
    pools = GlobalPools(
        usd_liquidity_tightness=0.58,
        critical_minerals_pain=0.34,
        global_trade_demand=0.54,
        east_asia_tension=0.46,
    )

    # Initial 2026Q1 CHN State (ISTJ, 18 months to late-2027 5-year cycle node)
    cn_env = EnvironmentState(
        external_shock=0.46,
        proxy_stress=0.62,
        months_to_cycle_node=18.0,
        trauma_trigger=False,
        misery_index=0.62,
        debt_service_ratio=0.80,
        fiscal_tightness=0.68,
        asset_wealth_drag=0.54,
        real_cushion=0.42,
        rival_name="USA (ENTP)",
        rival_power_ratio=0.92,
        rival_pain=0.42,
        global_liquidity_squeeze=pools.usd_liquidity_tightness,
    )

    # Initial 2026Q1 USA State (ENTP, 9 months to Nov 2026 Midterm Election -> then 24m cycles)
    us_env = EnvironmentState(
        external_shock=0.52,
        proxy_stress=0.48,
        months_to_cycle_node=9.0,
        trauma_trigger=False,
        misery_index=0.36,
        debt_service_ratio=0.48,
        fiscal_tightness=0.62,  # High ~21% federal net interest / revenue
        asset_wealth_drag=0.22,
        real_cushion=0.62,
        rival_name="CHN (ISTJ)",
        rival_power_ratio=1.10,
        rival_pain=pools.critical_minerals_pain,
        global_liquidity_squeeze=pools.usd_liquidity_tightness,
    )

    shocks = list(custom_shocks or [])
    if not shocks:
        if scenario == "us_tech_tariff_blitz":
            shocks = [
                BilateralShock(2, us_blitz_boost=0.38, us_trauma_trigger=True, cn_trauma_trigger=True,
                               note="2026Q3 中期选举前夕美方发动极限芯片封锁与高关税突袭"),
                BilateralShock(3, us_blitz_boost=0.22, us_trauma_trigger=True, cn_trauma_trigger=True,
                               note="2026Q4 选前升级脉冲延续"),
            ]
        elif scenario == "global_recession_crash":
            shocks = [
                BilateralShock(3, global_recession_hit=0.38, note="2026Q4 全球金融衰退与美股深跌冲击"),
                BilateralShock(4, global_recession_hit=0.25, note="2027Q1 全球外需与信用收缩延续"),
            ]
    shock_map = {s.quarter_idx: s for s in shocks}

    cn_theories = {"v1_base_ocean", "v2_econ_scarcity_signaling", "v3_rival_asymmetry", "v4_global_financial_cycle"}
    records: List[Dict[str, Any]] = []

    start_year = 2026
    for q in range(num_quarters):
        yr = start_year + q // 4
        qtr = (q % 4) + 1
        label = f"{yr}Q{qtr}"

        sh = shock_map.get(q)
        event_note = ""
        if sh is not None:
            event_note = sh.note
            if sh.us_blitz_boost > 0:
                us_env.external_shock = round(_clamp(us_env.external_shock + sh.us_blitz_boost), 4)
                pools.east_asia_tension = round(_clamp(pools.east_asia_tension + 0.30 * sh.us_blitz_boost), 4)
            if sh.us_trauma_trigger:
                us_env.trauma_trigger = True
            if sh.cn_trauma_trigger:
                cn_env.trauma_trigger = True
            if sh.global_recession_hit > 0:
                us_env.asset_wealth_drag = round(_clamp(us_env.asset_wealth_drag + sh.global_recession_hit), 4)
                us_env.misery_index = round(_clamp(us_env.misery_index + 0.55 * sh.global_recession_hit), 4)
                us_env.real_cushion = round(_clamp(us_env.real_cushion - 0.65 * sh.global_recession_hit, 0.16, 0.88), 4)
                pools.global_trade_demand = round(_clamp(pools.global_trade_demand - 0.65 * sh.global_recession_hit, 0.12, 0.90), 4)
                cn_env.misery_index = round(_clamp(cn_env.misery_index + 0.35 * sh.global_recession_hit), 4)

        # --- Step 1: USA Brain (ENTP) decides its move ---
        us_prob, us_4d, us_bd = predict_usa_entp_response(usa, us_env, use_dynamic_hijack=True)
        us_tariff_sanction = us_4d["external_counterstrike"]
        us_deal = us_4d["tactical_openness"]

        # --- Step 2: CHN Brain (ISTJ) observes USA's move + GlobalPools (OOS-calibrated 0.68 pass-through) ---
        cn_env.external_shock = round(_clamp(0.32 * pools.east_asia_tension + 0.68 * us_tariff_sanction), 4)
        cn_env.rival_pain = round(_clamp(0.50 * us_deal + 0.50 * pools.critical_minerals_pain), 4)
        cn_env.global_liquidity_squeeze = pools.usd_liquidity_tightness
        if us_tariff_sanction >= 0.78 and us_env.trauma_trigger:
            cn_env.trauma_trigger = True

        cn_prob, cn_4d, cn_bd = predict_multidimensional_response(
            chn, cn_env, active_theories=cn_theories, use_dynamic_hijack=True
        )
        cn_counter = cn_4d["external_counterstrike"]
        cn_open = cn_4d["tactical_openness"]

        # Classify emergent bilateral regime
        if us_tariff_sanction > 0.65 and cn_counter > 0.52:
            regime = "双边高烈度对抗（创伤升级）"
        elif us_deal > 0.58 and cn_open > 0.55:
            regime = "双脑自发休战窗口（痛感/周期趋同）"
        elif us_tariff_sanction > 0.60 and cn_open >= 0.50:
            regime = "美方单边施压 · 中方韧性稳盘"
        elif pools.global_trade_demand < 0.36:
            regime = "全球衰退挤压 · 务实避险协同"
        else:
            regime = "竞合紧平衡（斗而不破）"

        records.append(
            {
                "quarter_idx": q,
                "label": label,
                "regime": regime,
                "event_note": event_note,
                "pools": asdict(pools),
                "usa": {
                    "hardline_prob": round(us_prob, 4),
                    "esi": us_bd["esi"],
                    "m_cycle": us_bd["m_cycle"],
                    "months_to_election": us_env.months_to_cycle_node,
                    "real_cushion": us_env.real_cushion,
                    "supply_blowback": us_env.rival_pain,
                    "trauma": us_env.trauma_trigger,
                    "action_4d": us_4d,
                },
                "chn": {
                    "hardline_prob": round(cn_prob, 4),
                    "esi": cn_bd["esi"],
                    "m_cycle": round(cn_bd["m_cycle"], 3),
                    "months_to_cycle": cn_env.months_to_cycle_node,
                    "real_cushion": cn_env.real_cushion,
                    "trauma": cn_env.trauma_trigger,
                    "action_4d": cn_4d,
                },
            }
        )

        # --- Step 3: Shared Global Pools & Both Nations' Macro Feedback (t -> t+1) ---
        # 3a. Critical minerals & supply-chain inflation pain (OOS-calibrated 0.58 pass-through)
        new_minerals_pain = _clamp(
            0.62 * pools.critical_minerals_pain
            + 0.58 * cn_counter
            + 0.14 * us_tariff_sanction
            - 0.24 * cn_open
            - 0.14 * us_deal
            + 0.04,
            0.12,
            0.96,
        )
        # 3b. USD Liquidity Tightness (rises with US inflation/minerals blowback, falls in Wall St crash)
        new_usd_tight = _clamp(
            0.72 * pools.usd_liquidity_tightness
            + 0.24 * new_minerals_pain
            + 0.12 * us_env.fiscal_tightness
            - 0.28 * us_env.asset_wealth_drag
            - 0.05,
            0.12,
            0.95,
        )
        # 3c. Global Trade Demand
        new_trade_demand = _clamp(
            0.74 * pools.global_trade_demand
            + 0.16 * us_deal
            + 0.16 * cn_open
            - 0.18 * us_tariff_sanction
            - 0.14 * cn_counter
            + 0.08,
            0.14,
            0.90,
        )
        # 3d. East Asia Tension (OOS-calibrated 0.18 truce cooling gain)
        truce_cool = 0.18 if (us_deal > 0.55 and cn_open > 0.52) else 0.0
        new_tension = _clamp(
            0.70 * pools.east_asia_tension
            + 0.22 * us_tariff_sanction
            + 0.18 * cn_counter
            - 0.14 * us_deal
            - 0.12 * cn_open
            - truce_cool
            + 0.05,
            0.15,
            0.96,
        )
        pools = GlobalPools(
            usd_liquidity_tightness=round(new_usd_tight, 4),
            critical_minerals_pain=round(new_minerals_pain, 4),
            global_trade_demand=round(new_trade_demand, 4),
            east_asia_tension=round(new_tension, 4),
        )

        # 3e. Update USA internal state & real 24-month electoral calendar
        us_dt = us_env.months_to_cycle_node - 3.0
        if us_dt <= 0.0:
            us_dt = 24.0 + us_dt  # 2-year Midterm <-> Presidential rhythm
        us_env.months_to_cycle_node = us_dt
        us_env.misery_index = round(_clamp(0.70 * us_env.misery_index + 0.28 * pools.critical_minerals_pain + 0.10 * us_tariff_sanction - 0.10 * pools.global_trade_demand + 0.02, 0.15, 0.92), 4)
        us_env.asset_wealth_drag = round(_clamp(0.72 * us_env.asset_wealth_drag + 0.22 * us_tariff_sanction + 0.18 * pools.critical_minerals_pain - 0.22 * us_deal - 0.06, 0.08, 0.88), 4)
        us_env.proxy_stress = round(_clamp(0.45 * us_env.misery_index + 0.30 * us_env.asset_wealth_drag + 0.25 * us_env.fiscal_tightness), 4)
        us_env.real_cushion = round(_clamp(0.76 * us_env.real_cushion + 0.22 * pools.global_trade_demand + 0.10 * us_deal - 0.20 * us_env.proxy_stress - 0.02, 0.18, 0.88), 4)
        us_env.rival_pain = round(_clamp(0.65 * pools.critical_minerals_pain + 0.35 * us_env.asset_wealth_drag), 4)
        us_env.external_shock = round(_clamp(0.65 * pools.east_asia_tension + 0.35 * cn_counter), 4)
        # Trauma subsides organically once voter blowback forces truce OR tension eases
        us_env.trauma_trigger = us_env.trauma_trigger and (pools.east_asia_tension > 0.62 and us_env.rival_pain < 0.66)

        # 3f. Update CHN internal state & 60-month cycle
        cn_dt = cn_env.months_to_cycle_node - 3.0
        if cn_dt <= 0.0:
            cn_dt = 60.0 + cn_dt
        cn_env.months_to_cycle_node = cn_dt
        cn_env.misery_index = round(_clamp(0.76 * cn_env.misery_index + 0.16 * (1.0 - pools.global_trade_demand) + 0.10 * us_tariff_sanction - 0.12 * cn_open + 0.04, 0.18, 0.94), 4)
        cn_env.fiscal_tightness = round(_clamp(0.78 * cn_env.fiscal_tightness + 0.14 * max(0.0, cn_4d["industrial_mobilization"] - 0.55) + 0.08 * (1.0 - pools.global_trade_demand) - 0.08 * cn_open + 0.05, 0.20, 0.94), 4)
        cn_env.proxy_stress = round(_clamp(0.38 * cn_env.misery_index + 0.32 * cn_env.debt_service_ratio + 0.30 * cn_env.fiscal_tightness), 4)
        cn_env.real_cushion = round(_clamp(0.76 * cn_env.real_cushion + 0.20 * pools.global_trade_demand + 0.10 * cn_open - 0.22 * cn_env.proxy_stress + 0.02, 0.16, 0.86), 4)
        cn_env.trauma_trigger = cn_env.trauma_trigger and (pools.east_asia_tension > 0.58 and us_tariff_sanction > 0.58)

    truce_quarters = [r["label"] for r in records if "休战" in r["regime"]]
    clash_quarters = [r["label"] for r in records if "高烈度对抗" in r["regime"]]
    return {
        "scenario": scenario,
        "num_quarters": num_quarters,
        "summary": {
            "avg_tension": round(sum(r["pools"]["east_asia_tension"] for r in records) / len(records), 4),
            "peak_minerals_pain": round(max(r["pools"]["critical_minerals_pain"] for r in records), 4),
            "avg_us_esi": round(sum(r["usa"]["esi"] for r in records) / len(records), 4),
            "avg_cn_esi": round(sum(r["chn"]["esi"] for r in records) / len(records), 4),
            "clash_quarters": clash_quarters,
            "truce_quarters": truce_quarters,
        },
        "records": records,
    }


if __name__ == "__main__":
    for sc, title in [
        ("baseline_election_wave", "剧本1：自然选举周期与紧平衡竞合（无额外突袭）"),
        ("us_tech_tariff_blitz", "剧本2：2026Q3 选前美方发动极限芯片与关税突袭"),
        ("global_recession_crash", "剧本3：2026Q4 全球金融衰退与美股暴跌冲击"),
    ]:
        res = run_chn_usa_bilateral_game(scenario=sc, num_quarters=16)
        sm = res["summary"]
        print(f"\n=== 中美双脑联动推演：{title} ===")
        print(
            f"平均紧张度={sm['avg_tension']:.2f} | 峰值矿产通胀痛感={sm['peak_minerals_pain']:.2f} | "
            f"美均ESI={sm['avg_us_esi']:.2f} 中均ESI={sm['avg_cn_esi']:.2f} | "
            f"对抗期={len(sm['clash_quarters'])}季 | 自发休战期={len(sm['truce_quarters'])}季"
        )
        print("-" * 116)
        for r in res["records"]:
            u, c, p = r["usa"], r["chn"], r["pools"]
            print(
                f"{r['label']} | 美(选{u['months_to_election']:2.0f}m 关税={u['action_4d']['external_counterstrike']:.2f} 交易={u['action_4d']['tactical_openness']:.2f} 痛={u['supply_blowback']:.2f}) "
                f"↔ 中(反制={c['action_4d']['external_counterstrike']:.2f} 开放={c['action_4d']['tactical_openness']:.2f} 缓={c['real_cushion']:.2f}) "
                f"| 矿痛={p['critical_minerals_pain']:.2f} 紧张={p['east_asia_tension']:.2f} | {r['regime']}"
            )
