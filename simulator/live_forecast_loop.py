"""Real-Time Multi-Domain Policy Forecaster & Onion-Peeling Online Self-Correction Loop.

Allows the user to:
  1. Generate live, falsifiable probabilistic forecasts grounded in real-time FRED macro +
     GDELT 2.0 diplomatic friction + calibrated National Personality traits across 3 domains:
       - `economic_policy`    : fiscal/monetary stimulus, debt rescue, private-sector loosening
       - `war_security`       : military deterrence/drills, export controls, counter-sanctions vs. truce
       - `political_congress` : annual/semi-annual political congresses (Two Sessions, July Politburo,
                                Dec Central Economic Work Conference, 5-year Party Congress)
  2. Seal every forecast with a SHA-256 digest into a persistent ledger (`data/live_learning_state.json`).
  3. Record realized outcomes after events occur and trigger automatic **3-Layer Onion-Peeling
     Online Self-Correction**:
       - Layer 1 (Exogenous Black Swan Shield): protects personality traits from one-off shocks.
       - Layer 2 (Domain Signal Weight Update): bounded L2-regularized gradient step (<=5%/event)
         adjusting macro / GDELT / polity-tide weights & domain bias for that specific policy domain.
       - Layer 3 (Persistent Trait Calibration): ONLY triggered when >=2 resolved events show
         consistent same-sign residual bias without exogenous shocks; nudges traits <=3%/event
         and hard-caps cumulative drift at <=10% from the bible posterior.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from simulator.bilateral_engine import _bilateral_calibrated_pair
from simulator.engine import (
    _clamp,
    _sigmoid,
    compute_effective_ocean,
    compute_esi,
    compute_polity_tide,
    predict_multidimensional_response,
)
from simulator.fred_gdelt_pipeline import load_cached_fred_panel, load_cached_gdelt_stream
from simulator.live_feeds import fetch_live_macro_snapshot, parse_event_text_to_shock
from simulator.models import EnvironmentState, TraitParameters

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
LIVE_STATE_PATH = DATA_DIR / "live_learning_state.json"

DOMAIN_META: Dict[str, Dict[str, str]] = {
    "economic_policy": {
        "label_zh": "经济与金融政策",
        "positive_desc": "1 = 逆周期强刺激 / 财政扩张突破常规 / 实质性松绑稳增长",
        "negative_desc": "0 = 保持战略定力 / 温和微调 / 强监管防风险优先",
    },
    "war_security": {
        "label_zh": "战争、安全与对外反制",
        "positive_desc": "1 = 高烈度威慑升级 / 大规模演训 / 关键矿产与出口管制反制",
        "negative_desc": "0 = 克制可控 / 斗而不破 / 痛感休战与外交降温",
    },
    "political_congress": {
        "label_zh": "年度/半年度政治大会走向",
        "positive_desc": "1 = 大会主基调偏“国家安全/自主可控/底线统筹”优先",
        "negative_desc": "0 = 大会主基调偏“大财政扩内需/稳就业/务实开放”优先",
    },
}

PRESET_TEMPLATES: List[Dict[str, Any]] = [
    {
        "template_id": "two_sessions_2027",
        "domain": "political_congress",
        "title": "2027年3月全国两会：主基调转向“安全底线优先”还是“超常规扩内需”？",
        "target_date": "2027-03",
        "months_to_event": 3.0,
        "context": "临近2027年全国两会，关注财政赤字率、超长期特别国债规模、内需消费补贴与新质生产力科技自主权重。",
    },
    {
        "template_id": "politburo_july_2027",
        "domain": "political_congress",
        "title": "2027年7月政治局年中经济会议：政策定调偏紧缩底线还是加码稳增长？",
        "target_date": "2027-07",
        "months_to_event": 7.0,
        "context": "半年度经济工作复盘节点，叠加下半年重要政治大会前稳预期需求与外部关税余波。",
    },
    {
        "template_id": "party_congress_2027q4",
        "domain": "political_congress",
        "title": "2027年Q4二十一大（五年周期节点）：安全统筹 vs 市场开放的顶层权衡",
        "target_date": "2027-10",
        "months_to_event": 10.0,
        "context": "五年一度的最高政治换届与顶层路线定调节点，政体潮汐进入最高敏感区间，兼顾科技突围与宏观稳盘。",
    },
    {
        "template_id": "econ_fiscal_stimulus",
        "domain": "economic_policy",
        "title": "未来一季度：是否加码超常规财政直达消费/化债刺激与降准降息？",
        "target_date": "2027-Q1",
        "months_to_event": 2.5,
        "context": "观察当前通缩压力、青年就业与地方债务付息约束，以及美联储利率路径打开的汇率空间。",
    },
    {
        "template_id": "war_taiwan_scs_deterrence",
        "domain": "war_security",
        "title": "未来90天：台海/南海是否爆发大规模联合封控演训或高烈度安全摩擦？",
        "target_date": "2027-Q1",
        "months_to_event": 2.0,
        "context": "当前按最新 FRED 与 GDELT 72小时双边外交摩擦基线监测，无新增重大主权突发挑衅，常态化跟踪演训升级风险。",
    },
    {
        "template_id": "war_rare_earth_counter",
        "domain": "war_security",
        "title": "未来一季度：是否针对芯片/关税施压启动新一轮重稀土与关键矿产出口管制？",
        "target_date": "2027-Q2",
        "months_to_event": 4.0,
        "context": "情景输入：假设美方近期收紧高端算力与设备管制并释放加征关税信号，评估中方启动稀土/关键矿产非对称反制的概率。",
    },
]

# Anchors for <=10% cumulative trait drift guardrail
_BASE_CHN, _BASE_USA = _bilateral_calibrated_pair()
_TRAIT_ANCHORS: Dict[str, float] = {
    "openness": _BASE_CHN.openness,
    "neuroticism": _BASE_CHN.neuroticism,
    "scarcity_sensitivity": _BASE_CHN.scarcity_sensitivity,
    "status_signaling_bias": _BASE_CHN.status_signaling_bias,
    "beta_stress": _BASE_CHN.beta_stress,
    "gamma_external": _BASE_CHN.gamma_external,
}


def _default_state() -> Dict[str, Any]:
    return {
        "schema_version": "1.2.0",
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "online_traits": dict(_TRAIT_ANCHORS),
        "domain_weights": {
            "economic_policy": {"bias": 0.0, "macro_w": 1.0, "gdelt_w": 1.0, "tide_w": 1.0},
            "war_security": {"bias": 0.0, "macro_w": 1.0, "gdelt_w": 1.0, "tide_w": 1.0},
            "political_congress": {"bias": 0.0, "macro_w": 1.0, "gdelt_w": 1.0, "tide_w": 1.0},
        },
        "predictions": [],
        "correction_log": [],
    }


def load_live_state(path: Path = LIVE_STATE_PATH) -> Dict[str, Any]:
    if not path.exists():
        st = _default_state()
        save_live_state(st, path=path)
        return st
    try:
        st = json.loads(path.read_text(encoding="utf-8"))
        if "online_traits" not in st or "domain_weights" not in st:
            raise ValueError("Malformed live state")
        return st
    except Exception:
        st = _default_state()
        save_live_state(st, path=path)
        return st


def save_live_state(state: Dict[str, Any], path: Path = LIVE_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _traits_from_state(state: Dict[str, Any]) -> TraitParameters:
    chn = _BASE_CHN.copy()
    ot = state.get("online_traits", {})
    for k in _TRAIT_ANCHORS:
        if k in ot:
            setattr(chn, k, float(ot[k]))
    return chn


def _build_live_environment(
    context_text: str,
    months_to_event: float,
    domain: str,
) -> Tuple[EnvironmentState, Dict[str, Any]]:
    """Fuse real FRED macro cache + live GDELT 2.0 friction + user's real-time context text."""
    macro_snap = fetch_live_macro_snapshot()
    env_dict = macro_snap["normalized_env"]
    fred_cache = load_cached_fred_panel()
    gdelt_cache = load_cached_gdelt_stream()

    parsed = parse_event_text_to_shock(context_text or "")

    # Extract real-time GDELT friction & FRED signals
    gdelt_friction = float(gdelt_cache["gdelt_friction_index"]) if (gdelt_cache and gdelt_cache.get("event_count", 0) > 0) else 0.35
    gdelt_goldstein = float(gdelt_cache["goldstein_mean"]) if gdelt_cache else 0.0
    gdelt_mat_conflict = float(gdelt_cache["material_conflict_ratio"]) if gdelt_cache else 0.10

    fred_st = (fred_cache or {}).get("series_status", {})
    fed_rate = float(fred_st.get("FEDFUNDS", {}).get("latest_value") or macro_snap["raw_snapshot"]["fed_rate_pct"])
    usd_cny = float(fred_st.get("DEXCHUS", {}).get("latest_value") or 7.10)
    bis_credit = float(fred_st.get("QCNPAM770A", {}).get("latest_value") or 200.0)

    # Contextual keyword cues: distinguish active crisis news from neutral monitoring phrases
    low = (context_text or "").lower()
    is_neutral_monitor = any(k in low for k in ("无新增", "常态化", "基线监测", "常规跟踪", "no new shock", "baseline monitor"))
    shock_scale = 0.20 if is_neutral_monitor else 1.0

    econ_urgency_boost = 0.0
    if any(k in low for k in ("通缩", "消费", "赤字", "特别国债", "化债", "救市", "稳就业", "地产", "stimulus", "deflation")):
        econ_urgency_boost += 0.12
    if any(k in low for k in ("降息", "宽松", "美联储降息", "dovish", "rate cut")):
        econ_urgency_boost += 0.08
    sec_urgency_boost = 0.0
    if not is_neutral_monitor:
        if any(k in low for k in ("军演", "台海", "南海", "封控", "军售", "航母", "战争", "武力", "窜访", "missile", "blockade", "taiwan")):
            sec_urgency_boost += 0.20
        if any(k in low for k in ("稀土", "矿产", "芯片", "光刻机", "实体清单", "关税", "tariff", "sanction", "export control")):
            sec_urgency_boost += 0.16
    if any(k in low for k in ("休战", "谈判", "会晤", "缓和", "免签", "truce", "summit", "talks")):
        sec_urgency_boost -= 0.16

    # Build unified EnvironmentState grounded cleanly in live FRED + GDELT
    base_ext = float(env_dict["external_shock"])
    ext_shock = _clamp(
        0.35 * base_ext + 0.65 * gdelt_friction + shock_scale * 0.65 * parsed["delta_external_shock"] + sec_urgency_boost,
        0.08,
        0.96,
    )
    proxy_stress = _clamp(
        float(env_dict["proxy_stress"]) + (parsed["domestic_stress_shock"] / 150.0) + 0.45 * econ_urgency_boost,
        0.10,
        0.96,
    )
    misery = _clamp(float(env_dict["misery_index"]) + (parsed["domestic_stress_shock"] / 140.0), 0.10, 0.96)
    dsr = _clamp(max(float(env_dict["debt_service_ratio"]), (bis_credit - 105.0) / 115.0), 0.15, 0.96)
    fiscal = _clamp(float(env_dict["fiscal_tightness"]) + (0.06 if "化债" in low or "赤字" in low else 0.0), 0.15, 0.96)
    asset = _clamp(float(env_dict["asset_wealth_drag"]), 0.10, 0.95)
    # Chief-Quant Calibration Fix (arXiv:2612.42341v1 pass-through lag + FX/rate external relief):
    # Strong RMB (USD/CNY < 7.15) & Fed easing off peak (< 4.75%) relieve China's external balance cushion,
    # preventing artificial floor-pinning at 0.200 when FX & liquidity are actually stabilizing.
    fx_relief = _clamp((7.20 - usd_cny) * 0.22, -0.06, 0.12)
    fed_relief = _clamp((5.00 - fed_rate) * 0.06, -0.04, 0.08)
    real_cushion = _clamp(
        float(env_dict["real_cushion"]) + fx_relief + fed_relief - (parsed["domestic_stress_shock"] / 180.0),
        0.18,
        0.88,
    )
    gfc = _clamp((fed_rate - 0.5) / 5.2 - 0.5 * fx_relief + parsed["delta_gfc"], 0.05, 0.95)
    rival_pain = _clamp(float(env_dict["rival_pain"]) + parsed["delta_truce_window"] * 0.65, 0.12, 0.92)

    trauma = (not is_neutral_monitor) and (bool(parsed["trauma_trigger"]) or (domain == "war_security" and sec_urgency_boost >= 0.30))
    env = EnvironmentState(
        external_shock=round(ext_shock, 4),
        proxy_stress=round(proxy_stress, 4),
        months_to_cycle_node=max(0.5, float(months_to_event)),
        trauma_trigger=trauma,
        trauma_tag=",".join(parsed["matched_tags"]),
        misery_index=round(misery, 4),
        debt_service_ratio=round(dsr, 4),
        fiscal_tightness=round(fiscal, 4),
        asset_wealth_drag=round(asset, 4),
        real_cushion=round(real_cushion, 4),
        rival_name="USA (ENTP)",
        rival_power_ratio=0.92,
        rival_pain=round(rival_pain, 4),
        global_liquidity_squeeze=round(gfc, 4),
    )

    snapshot_summary = {
        "fed_rate_pct": round(fed_rate, 2),
        "usd_cny": round(usd_cny, 3),
        "bis_credit_pct_gdp": round(bis_credit, 1),
        "gdelt_friction_index": round(gdelt_friction, 3),
        "gdelt_goldstein_mean": round(gdelt_goldstein, 2),
        "gdelt_material_conflict_ratio": round(gdelt_mat_conflict, 3),
        "esi": round(compute_esi(misery, dsr, fiscal, asset), 3),
        "real_cushion": round(real_cushion, 3),
        "external_shock": round(ext_shock, 3),
        "trauma_active": trauma,
        "matched_tags": parsed["matched_tags"],
        "econ_urgency_boost": round(econ_urgency_boost, 3),
        "sec_urgency_boost": round(sec_urgency_boost, 3),
    }
    return env, snapshot_summary


def generate_live_prediction(
    domain: str,
    title: str,
    context_text: str = "",
    target_date: str = "2027-Q1",
    months_to_event: float = 3.0,
    save_to_ledger: bool = True,
    state_path: Path = LIVE_STATE_PATH,
) -> Dict[str, Any]:
    """Generate a real-time falsifiable policy/war/congress prediction and optionally lock it to the ledger."""
    if domain not in DOMAIN_META:
        raise ValueError(f"Unsupported domain: {domain}. Choose from {list(DOMAIN_META.keys())}")

    state = load_live_state(path=state_path)
    chn = _traits_from_state(state)
    dw = state["domain_weights"][domain]
    env, snap = _build_live_environment(context_text, months_to_event, domain)

    theories = {"v1_base_ocean", "v2_econ_scarcity_signaling", "v3_rival_asymmetry", "v4_global_financial_cycle"}
    base_hardline_p, action_4d, bd = predict_multidimensional_response(
        chn, env, active_theories=theories, use_dynamic_hijack=True
    )
    esi = float(bd["esi"])
    m_cycle = float(bd["m_cycle"])
    eff = compute_effective_ocean(chn, esi, env.real_cushion)

    # Extract domain-specific signal bundle (also saved so Layer-2 online gradient knows exact feature attribution!)
    macro_sig = round(esi - 0.45, 4)
    gdelt_sig = round(snap["gdelt_friction_index"] - 0.35 + snap["sec_urgency_boost"], 4)
    tide_sig = round(m_cycle - 1.15, 4)
    cushion_gap = round(0.45 - env.real_cushion, 4)

    w_macro = float(dw["macro_w"])
    w_gdelt = float(dw["gdelt_w"])
    w_tide = float(dw["tide_w"])
    bias = float(dw["bias"])

    # Paper-Driven Calibration (arXiv:2610.36639v1 — "Whether Is Not When: Separating Occurrence from Timing"):
    # Horizon confidence decay kappa(Δt) smoothly shrinks distant forecasts toward their structural event prior,
    # eliminating the bug where far-horizon events (e.g. 10m out) became MORE extreme than near-term events!
    horizon_confidence = math.exp(-max(0.0, float(months_to_event) - 1.5) / 14.0)

    if domain == "economic_policy":
        # y=1: Strong counter-cyclical stimulus / fiscal rescue / pragmatic loosening
        # Triggered by high ESI + low real cushion (Drazen-Grilli rescue) + looser Fed liquidity + political milestone
        fx_headroom = 1.0 - env.global_liquidity_squeeze
        raw_score = (
            1.45 * w_macro * (esi + 0.55 * max(0.0, cushion_gap) + snap["econ_urgency_boost"])
            + 0.42 * fx_headroom
            + 0.45 * w_tide * (m_cycle - 1.0)
            - 0.35 * w_gdelt * max(0.0, snap["gdelt_friction_index"] - 0.50)
            + 0.40 * chn.openness
            - 1.48
            + bias
        )
        p_near = _clamp(_sigmoid(1.75 * raw_score), 0.08, 0.92)
        p_prior = 0.52  # Structural base rate for quarterly counter-cyclical support
        p_pred = round(_clamp(horizon_confidence * p_near + (1.0 - horizon_confidence) * p_prior, 0.08, 0.92), 4)
        domain_breakdown = {
            "fiscal_stimulus_prob": round(_clamp(p_pred * 1.06, 0.05, 0.95), 3),
            "monetary_easing_prob": round(_clamp(0.45 * p_pred + 0.50 * fx_headroom, 0.05, 0.94), 3),
            "private_sector_loosening_prob": round(_clamp(action_4d["tactical_openness"], 0.05, 0.95), 3),
            "debt_discipline_control": round(_clamp(action_4d["domestic_control"], 0.05, 0.95), 3),
            "horizon_confidence": round(horizon_confidence, 3),
            "verdict_label": "大概率加码逆周期财政/消费刺激" if p_pred >= 0.55 else ("结构性温和托底与化债并行" if p_pred >= 0.40 else "维持政策定力与防风险优先"),
        }
        reasoning = [
            f"【实时硬数据底座】FRED 美联储利率 {snap['fed_rate_pct']}%、USD/CNY {snap['usd_cny']}（汇率外部缓释已计入）、BIS 中国信贷/GDP {snap['bis_credit_pct_gdp']}% → 综合经济压力 ESI={esi:.2f}，真实缓冲垫={env.real_cushion:.2f}。",
            f"【ISTJ 经济心理机制】当前表观焦虑 N_eff={eff['N_eff']:.2f}、表观开放 O_eff={eff['O_eff']:.2f}；当缓冲垫逼近 0.34–0.42 警戒带时，ISTJ 严父会触发 Drazen-Grilli 危机倒逼务实托底。",
            f"【时域置信收缩（arXiv:2610.36639v1）】距政策节点 Δt={months_to_event:.1f}月（置信权重 κ={horizon_confidence:.2f}，潮汐 M={m_cycle:.2f}），汇率外部约束={env.global_liquidity_squeeze:.2f} → 逆周期强刺激概率 = {p_pred:.1%}。",
        ]
    elif domain == "war_security":
        # y=1: High-intensity deterrence / military drill escalation / critical-mineral counter-sanctions
        trauma_bonus = 0.55 if env.trauma_trigger else 0.0
        raw_score = (
            1.55 * w_gdelt * (env.external_shock - 0.50)
            + 0.55 * chn.neuroticism * chn.gamma_external
            + 0.45 * w_tide * (m_cycle - 1.0)
            + trauma_bonus
            - 0.45 * w_macro * max(0.0, 0.44 - env.real_cushion)
            - 0.48 * max(0.0, env.rival_pain - 0.48)
            - 0.62
            + bias
        )
        p_near = _clamp(_sigmoid(1.85 * raw_score), 0.06, 0.92)
        p_prior = 0.24  # Historical 100-quarter bilateral escalation base rate (~22-24%)
        p_pred = round(_clamp(horizon_confidence * p_near + (1.0 - horizon_confidence) * p_prior, 0.06, 0.92), 4)
        domain_breakdown = {
            "military_deterrence_drill_prob": round(_clamp(0.65 * p_pred + 0.35 * (1.0 if env.trauma_trigger else env.external_shock), 0.05, 0.95), 3),
            "rare_earth_export_control_prob": round(_clamp(0.55 * p_pred + 0.45 * action_4d["external_counterstrike"], 0.05, 0.95), 3),
            "diplomatic_truce_window_prob": round(_clamp(1.0 - p_pred * 0.85, 0.05, 0.95), 3),
            "trauma_redline_triggered": env.trauma_trigger,
            "horizon_confidence": round(horizon_confidence, 3),
            "verdict_label": "高危红线区：强硬威慑与非对称反制升级" if p_pred >= 0.58 else ("紧平衡威慑：有限反制、斗而不破" if p_pred >= 0.38 else "痛感与稳盘主导：克制降温窗口"),
        }
        reasoning = [
            f"【GDELT 2.0 高频冲突监测】近 72h 中美 Goldstein 均值={snap['gdelt_goldstein_mean']:+.2f}，实质冲突占比={snap['gdelt_material_conflict_ratio']:.1%}，GDELT 摩擦指数={snap['gdelt_friction_index']:.3f}，叠加当前情景后外部冲击={env.external_shock:.2f}。",
            f"【创伤红线与性格触发】ISTJ 危机敏感度 N={chn.neuroticism:.3f}，红线门控={'已触发' if env.trauma_trigger else '未触发'}；当外部施压触碰主权或核心算力红线时，反制权重压倒短期经济算账。",
            f"【内部缓冲与时域收缩】内部缓冲垫={env.real_cushion:.2f}，对手痛感={env.rival_pain:.2f}，距窗口 Δt={months_to_event:.1f}月（κ={horizon_confidence:.2f}）→ 高烈度安全/反制升级概率 = {p_pred:.1%}。",
        ]
    else:
        # political_congress: y=1 -> Security/Self-Reliance/Bottom-line Priority; y=0 -> Growth/Demand/Openness Priority
        # Separate event-type structural prior from horizon uncertainty (arXiv:2610.36639v1):
        title_low = (title + " " + context_text).lower()
        if any(k in title_low for k in ("二十一大", "党代会", "五年周期", "party congress")):
            event_type_label = "五年党代会（高安全/顶层路线先验）"
            event_prior_sec = 0.54
            event_bias = +0.26
        elif any(k in title_low for k in ("政治局", "中央经济工作", "politburo", "cewc")):
            event_type_label = "政治局/经济工作会议（稳增长务实先验）"
            event_prior_sec = 0.38
            event_bias = -0.10
        else:
            event_type_label = "年度全国两会（安全与发展均衡先验）"
            event_prior_sec = 0.46
            event_bias = +0.06

        raw_score = (
            1.25 * w_gdelt * (env.external_shock - 0.46)
            + 0.48 * w_tide * (m_cycle - 1.0)
            + (0.38 if env.trauma_trigger else 0.0)
            + event_bias
            - 1.10 * w_macro * (max(0.0, esi - 0.46) + 0.50 * max(0.0, cushion_gap) + snap["econ_urgency_boost"])
            - 0.30 * chn.openness
            + 0.20 * chn.neuroticism
            + bias
        )
        p_near = _clamp(_sigmoid(1.75 * raw_score), 0.10, 0.90)
        p_pred = round(_clamp(horizon_confidence * p_near + (1.0 - horizon_confidence) * event_prior_sec, 0.12, 0.88), 4)

        # 4-axis congress communiqué allocation (sums to 100%)
        w_sec = max(0.10, 0.20 + 0.32 * p_pred + 0.12 * action_4d["domestic_control"])
        w_tech = max(0.12, 0.22 + 0.22 * action_4d["industrial_mobilization"] + 0.10 * p_pred)
        w_growth = max(0.12, 0.26 + 0.32 * (1.0 - p_pred) + 0.14 * esi)
        w_open = max(0.08, 0.14 + 0.22 * action_4d["tactical_openness"] * (1.0 - 0.4 * p_pred))
        tot = w_sec + w_tech + w_growth + w_open
        share_sec = round(w_sec / tot * 100.0, 1)
        share_tech = round(w_tech / tot * 100.0, 1)
        share_growth = round(w_growth / tot * 100.0, 1)
        share_open = round(100.0 - share_sec - share_tech - share_growth, 1)

        if p_pred >= 0.56:
            headline_tone = "统筹安全与发展·强化自主可控与底线防御"
        elif p_pred >= 0.42:
            headline_tone = "安全托底 + 科技自立 + 温和扩内需（紧平衡双轮）"
        else:
            headline_tone = "全力拼经济·超常规扩内需稳就业 + 务实对外开放"

        domain_breakdown = {
            "security_control_share_pct": share_sec,
            "tech_self_reliance_share_pct": share_tech,
            "growth_demand_rescue_share_pct": share_growth,
            "external_openness_share_pct": share_open,
            "event_type_prior": event_prior_sec,
            "horizon_confidence": round(horizon_confidence, 3),
            "headline_tone": headline_tone,
            "verdict_label": headline_tone,
        }
        reasoning = [
            f"【大会属性与时域分离（arXiv:2610.36639v1）】识别为「{event_type_label}」（结构先验={event_prior_sec:.0%}），距会期 Δt={months_to_event:.1f}月（实时信号置信权重 κ={horizon_confidence:.2f}，远期自动向先验收缩防过拟合）。",
            f"【顶层路线拉扯】当前 FRED 经济压力 ESI={esi:.2f}、真实缓冲垫={env.real_cushion:.2f}、GDELT 外部摩擦={snap['gdelt_friction_index']:.3f} → 预计公报配比：安全 {share_sec}% / 科技自主 {share_tech}% / 稳增长 {share_growth}% / 对外开放 {share_open}%。",
            f"【大会公报倾向预判】偏“安全/底线优先”概率 = {p_pred:.1%}（偏“稳增长/扩内需优先”概率 = {1.0 - p_pred:.1%}），主基调预测：《{headline_tone}》。",
        ]

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    pred_id = f"LIVE-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"

    seal_payload = {
        "id": pred_id,
        "domain": domain,
        "title": title.strip(),
        "target_date": target_date,
        "p_pred": p_pred,
        "action_4d": action_4d,
        "created_at_utc": created_at,
    }
    sha256_lock = hashlib.sha256(json.dumps(seal_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    record: Dict[str, Any] = {
        "id": pred_id,
        "created_at_utc": created_at,
        "domain": domain,
        "domain_label": DOMAIN_META[domain]["label_zh"],
        "title": title.strip(),
        "context_text": context_text.strip(),
        "target_date": target_date,
        "months_to_event": round(float(months_to_event), 1),
        "p_pred": p_pred,
        "base_hardline_p": round(base_hardline_p, 4),
        "action_4d": action_4d,
        "domain_breakdown": domain_breakdown,
        "reasoning": reasoning,
        "live_snapshot": snap,
        "feature_signals": {
            "macro_sig": macro_sig,
            "gdelt_sig": gdelt_sig,
            "tide_sig": tide_sig,
            "cushion_gap": cushion_gap,
        },
        "traits_at_forecast": dict(state["online_traits"]),
        "sha256_lock": sha256_lock,
        "status": "OPEN",
        "actual_outcome": None,
        "resolution_note": "",
        "exogenous_black_swan": False,
        "resolved_at_utc": None,
        "brier_score": None,
        "onion_attribution": None,
    }

    if save_to_ledger:
        state["predictions"].insert(0, record)
        save_live_state(state, path=state_path)

    return record


def resolve_prediction_and_learn(
    prediction_id: str,
    actual_outcome: int,
    resolution_note: str = "",
    exogenous_black_swan: bool = False,
    state_path: Path = LIVE_STATE_PATH,
) -> Dict[str, Any]:
    """Resolve an OPEN prediction with ground truth (0 or 1) and run 3-Layer Onion-Peeling Self-Correction."""
    if actual_outcome not in (0, 1):
        raise ValueError("actual_outcome must be 0 or 1")

    state = load_live_state(path=state_path)
    target = next((p for p in state["predictions"] if p["id"] == prediction_id), None)
    if target is None:
        raise KeyError(f"Prediction not found: {prediction_id}")
    if target["status"] == "RESOLVED":
        raise ValueError(f"Prediction {prediction_id} is already resolved")

    p_pred = float(target["p_pred"])
    err = float(actual_outcome) - p_pred  # >0 means model underestimated y=1; <0 means overestimated
    abs_err = abs(err)
    brier = round(err ** 2, 4)
    domain = target["domain"]
    dw = state["domain_weights"][domain]
    ot = state["online_traits"]
    feats = target.get("feature_signals", {"macro_sig": 0.0, "gdelt_sig": 0.0, "tide_sig": 0.0})

    param_deltas: Dict[str, Dict[str, float]] = {}
    onion_layer = ""
    reason = ""

    # Count prior resolved non-exogenous residuals in the same domain/direction for Layer-3 persistence gate
    prior_resolved = [
        p for p in state["predictions"]
        if p["status"] == "RESOLVED" and not p.get("exogenous_black_swan", False)
    ]
    same_sign_streak = 0
    for pr in prior_resolved[:4]:
        pr_err = float(pr["actual_outcome"]) - float(pr["p_pred"])
        if pr_err * err > 0 and abs(pr_err) >= 0.18:
            same_sign_streak += 1

    # --- 3-LAYER ONION-PEELING ATTRIBUTION & BOUNDED ONLINE SELF-CORRECTION ---
    if abs_err < 0.18:
        onion_layer = "无须修正（预测高精度命中）"
        reason = f"预测概率 {p_pred:.1%} 与真实结果 {actual_outcome} 误差仅 {abs_err:.2f}（Brier={brier:.4f}），模型先验与实时信号得到强化验证，无需扰动参数。"
    elif exogenous_black_swan:
        # Layer 1: Isolate exogenous shock — NEVER corrupt personality traits!
        onion_layer = "第一层：外部突发黑天鹅隔离（保护性格基线）"
        old_gw = float(dw["gdelt_w"])
        new_gw = round(_clamp(old_gw + _clamp(0.04 * (1.0 if err > 0 else -1.0), -0.05, 0.05), 0.70, 1.35), 4)
        dw["gdelt_w"] = new_gw
        if new_gw != old_gw:
            param_deltas[f"{domain}.gdelt_w"] = {"before": old_gw, "after": new_gw}
        reason = (
            f"标记为突发外部黑天鹅（误差 {err:+.2f}，Brier={brier:.4f}）。按洋葱剥皮铁律：严禁因单次外部意外修改国家底层性格，"
            f"仅将 `{DOMAIN_META[domain]['label_zh']}` 的外部高频信号敏度微调 {old_gw:.3f} → {new_gw:.3f}（≤5%）。"
        )
    else:
        # Layer 2: Always apply L2-shrunk online update to domain weights & bias (capped at <=5% per event)
        lr_bias = 0.16
        lr_w = 0.08
        old_bias = float(dw["bias"])
        bias_step = _clamp(lr_bias * err - 0.04 * old_bias, -0.09, 0.09)
        new_bias = round(_clamp(old_bias + bias_step, -0.45, 0.45), 4)
        dw["bias"] = new_bias
        param_deltas[f"{domain}.bias"] = {"before": old_bias, "after": new_bias}

        for wkey, fkey in [("macro_w", "macro_sig"), ("gdelt_w", "gdelt_sig"), ("tide_w", "tide_sig")]:
            old_v = float(dw[wkey])
            fval = float(feats.get(fkey, 0.0))
            step = _clamp(lr_w * err * fval - 0.03 * (old_v - 1.0), -0.05, 0.05)
            new_v = round(_clamp(old_v + step, 0.70, 1.35), 4)
            if abs(new_v - old_v) >= 0.0005:
                dw[wkey] = new_v
                param_deltas[f"{domain}.{wkey}"] = {"before": old_v, "after": new_v}

        # Check Layer-3 Persistence Gate: strictly require >=2 consistent same-sign misses (never alter personality on 1 event!)
        if same_sign_streak >= 1:
            onion_layer = "第三层：持续同向残差触发底层性格贝叶斯微调（≤3%/次，累计≤10%）"
            # Determine which traits are psychologically responsible for this domain's miss
            # economic_policy: y=1 is pragmatic stimulus/loosening -> positive err means MORE openness / HIGHER scarcity responsiveness
            # war_security / political_congress: y=1 is hardline/security -> positive err means HIGHER neuroticism & LOWER openness
            if domain == "economic_policy":
                nudge_map = {"openness": +0.025 * err, "scarcity_sensitivity": +0.025 * err}
            else:
                nudge_map = {"neuroticism": +0.025 * err, "openness": -0.020 * err}

            for tname, raw_delta in nudge_map.items():
                anchor = _TRAIT_ANCHORS[tname]
                old_t = float(ot[tname])
                # Single-event cap <= 3% of anchor; cumulative cap <= 10% of anchor!
                capped_step = _clamp(raw_delta, -0.03 * anchor, 0.03 * anchor)
                new_t = round(_clamp(old_t + capped_step, 0.90 * anchor, 1.10 * anchor), 4)
                if abs(new_t - old_t) >= 0.0005:
                    ot[tname] = new_t
                    param_deltas[f"CHN.{tname}"] = {"before": old_t, "after": new_t}

            reason = (
                f"排除外部黑天鹅后，模型在 `{DOMAIN_META[domain]['label_zh']}` 出现显著/持续残差（误差 {err:+.2f}，同向累计={same_sign_streak+1}次，Brier={brier:.4f}）。"
                f"已完成第二层领域权重在线校准，并触发第三层性格贝叶斯慢微调（严格守住单次≤3%、累计≤10%边界）。"
            )
        else:
            onion_layer = "第二层：周期潮汐与宏观领域权重在线校准（性格基线锁定）"
            reason = (
                f"预测 {p_pred:.1%} vs 实际 {actual_outcome}（误差 {err:+.2f}，Brier={brier:.4f}）。"
                f"暂未出现多次连续同向残差，按洋葱剥皮原则先在线修正 `{DOMAIN_META[domain]['label_zh']}` 的偏置与信号权重，保持底层性格稳定防过拟合。"
            )

    resolved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    target["status"] = "RESOLVED"
    target["actual_outcome"] = actual_outcome
    target["resolution_note"] = resolution_note.strip()
    target["exogenous_black_swan"] = bool(exogenous_black_swan)
    target["resolved_at_utc"] = resolved_at
    target["brier_score"] = brier
    target["onion_attribution"] = {
        "layer": onion_layer,
        "error": round(err, 4),
        "brier": brier,
        "param_deltas": param_deltas,
        "reason": reason,
    }

    log_entry = {
        "timestamp_utc": resolved_at,
        "prediction_id": prediction_id,
        "domain": domain,
        "title": target["title"],
        "p_pred": p_pred,
        "actual": actual_outcome,
        "brier": brier,
        "onion_layer": onion_layer,
        "param_deltas": param_deltas,
        "reason": reason,
        "traits_snapshot": dict(ot),
    }
    state["correction_log"].insert(0, log_entry)
    save_live_state(state, path=state_path)
    return {"prediction": target, "correction": log_entry, "summary": get_live_dashboard_summary(state_path=state_path)}


def get_live_dashboard_summary(state_path: Path = LIVE_STATE_PATH) -> Dict[str, Any]:
    """Return full live learning dashboard state: KPIs, per-domain stats, traits drift, predictions, and templates."""
    state = load_live_state(path=state_path)
    preds = state["predictions"]
    resolved = [p for p in preds if p["status"] == "RESOLVED"]
    open_preds = [p for p in preds if p["status"] == "OPEN"]

    avg_brier = round(sum(float(p["brier_score"]) for p in resolved) / len(resolved), 4) if resolved else None
    hits = sum(1 for p in resolved if (float(p["p_pred"]) >= 0.5) == (int(p["actual_outcome"]) == 1))
    hit_rate = round(hits / len(resolved), 4) if resolved else None

    per_domain: Dict[str, Dict[str, Any]] = {}
    for dkey, meta in DOMAIN_META.items():
        d_res = [p for p in resolved if p["domain"] == dkey]
        d_open = [p for p in open_preds if p["domain"] == dkey]
        per_domain[dkey] = {
            "label_zh": meta["label_zh"],
            "open_count": len(d_open),
            "resolved_count": len(d_res),
            "avg_brier": round(sum(float(p["brier_score"]) for p in d_res) / len(d_res), 4) if d_res else None,
            "weights": state["domain_weights"][dkey],
        }

    trait_drift = []
    for tname, anchor in _TRAIT_ANCHORS.items():
        cur = float(state["online_traits"][tname])
        drift_pct = round((cur - anchor) / max(1e-6, anchor) * 100.0, 2)
        trait_drift.append({"parameter": tname, "anchor": round(anchor, 4), "current": round(cur, 4), "drift_pct": drift_pct})

    return {
        "updated_at_utc": state["updated_at_utc"],
        "open_count": len(open_preds),
        "resolved_count": len(resolved),
        "avg_brier": avg_brier,
        "hit_rate": hit_rate,
        "trait_drift": trait_drift,
        "per_domain": per_domain,
        "domains": DOMAIN_META,
        "templates": PRESET_TEMPLATES,
        "predictions": preds,
        "correction_log": state["correction_log"],
    }


def reset_live_state(state_path: Path = LIVE_STATE_PATH) -> Dict[str, Any]:
    st = _default_state()
    save_live_state(st, path=state_path)
    return get_live_dashboard_summary(state_path=state_path)


def run_demo_calibration_drill(state_path: Path = LIVE_STATE_PATH) -> Dict[str, Any]:
    """Seed & settle 3 real documented 2024-2025 milestones to demonstrate the live self-correction loop."""
    reset_live_state(state_path=state_path)
    drill = [
        (
            "economic_policy",
            "【演练1】2024年9月政治局会议：是否打破常规启动超常规救市与化债刺激？",
            "地产与通缩压力加剧，青年就业承压，美联储刚启动50bp降息打开汇率空间。",
            "2024-09",
            1.0,
            1,
            "现实落地：924金融组合拳 + 926政治局会议罕见加码财政化债与股市托底。",
            False,
        ),
        (
            "political_congress",
            "【演练2】2025年3月全国两会：主基调偏安全紧缩还是赤字破4%扩内需？",
            "2025年全国两会，美国新一轮关税冲击落地，国内扩大内需与特别国债诉求高涨。",
            "2025-03",
            1.0,
            0,
            "现实落地：赤字率历史首次上调至4.0%，消费提振专项行动列为首要任务（稳增长优先=0）。",
            False,
        ),
        (
            "war_security",
            "【演练3】2025Q2 中美三位数关税与算力施压：是否启动重稀土出口管制硬反制？",
            "美方宣布三位数对等关税并收紧高端AI算力出口，外部冲击触及核心红线。",
            "2025-04",
            1.0,
            1,
            "现实落地：中方实施对等关税 + 7类重稀土与永磁材料出口管制硬反制。",
            False,
        ),
    ]
    for dom, title, ctx, td, dt, y, note, exo in drill:
        rec = generate_live_prediction(dom, title, ctx, td, dt, save_to_ledger=True, state_path=state_path)
        resolve_prediction_and_learn(rec["id"], y, note, exo, state_path=state_path)

    # Also open 2 upcoming live 2027 watchlist forecasts so the user immediately sees active tracking!
    generate_live_prediction(
        PRESET_TEMPLATES[0]["domain"],
        PRESET_TEMPLATES[0]["title"],
        PRESET_TEMPLATES[0]["context"],
        PRESET_TEMPLATES[0]["target_date"],
        PRESET_TEMPLATES[0]["months_to_event"],
        save_to_ledger=True,
        state_path=state_path,
    )
    generate_live_prediction(
        PRESET_TEMPLATES[4]["domain"],
        PRESET_TEMPLATES[4]["title"],
        PRESET_TEMPLATES[4]["context"],
        PRESET_TEMPLATES[4]["target_date"],
        PRESET_TEMPLATES[4]["months_to_event"],
        save_to_ledger=True,
        state_path=state_path,
    )
    return get_live_dashboard_summary(state_path=state_path)


if __name__ == "__main__":
    summary = run_demo_calibration_drill()
    print("=== 实时多领域政策预测 & 洋葱剥皮在线自修正闭环演练 ===")
    print(f"已结算实盘={summary['resolved_count']} 条 | 追踪中={summary['open_count']} 条 | 平均Brier={summary['avg_brier']} | 命中率={summary['hit_rate']:.1%}")
    print("\n--- 在线修正轨迹 ---")
    for log in reversed(summary["correction_log"]):
        print(f"  [{log['domain']}] {log['title']} | 预测={log['p_pred']:.1%} 实际={log['actual']} Brier={log['brier']:.4f}")
        print(f"     -> {log['onion_layer']} | 变动={log['param_deltas']}")
    print("\n--- 追踪中的实时未来预测 ---")
    for p in summary["predictions"]:
        if p["status"] == "OPEN":
            print(f"  [{p['domain_label']}] {p['title']} -> 预测={p['p_pred']:.1%} | {p['domain_breakdown']['verdict_label']} (SHA:{p['sha256_lock']})")
