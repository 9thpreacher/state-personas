"""Interactive 4-layer Cybernetic Closed-Loop Engine (Single-Nation Focus: CHN).

Closes the loop:
  TraitParameters x Polity Tide x DynamicEnvironment
      -> 4D ActionVector A(t)
      -> Reactive World & Domestic Economy Feedback
      -> Outcome Payoffs + Updated Environment E(t+1)
      -> Dual-Track Credibility Update + Slow Trait Plasticity + Onion-Peeling Attribution
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from simulator.engine import (
    _cap_delta,
    _clamp,
    compute_asymmetric_extraction_signaling,
    compute_effective_ocean,
    compute_esi,
    compute_polity_tide,
)
from simulator.models import TraitParameters


@dataclass
class EconomicIndicators:
    """Four macroeconomic drivers combined into the Economic Stress Index (ESI)."""

    misery_index: float = 0.42        # 0..1 (youth/job gap + inflation/deflation chill)
    debt_service_ratio: float = 0.48  # 0..1 (BIS household/corporate/LGFV debt service load)
    fiscal_tightness: float = 0.46    # 0..1 (1 - fiscal surplus/slack)
    asset_wealth_drag: float = 0.45   # 0..1 (property/equity slump & balance-sheet recession drag)


def compute_economic_stress_index(ind: EconomicIndicators) -> float:
    """Synthesize scientific macro drivers into bounded ESI in [0, 1]."""
    return compute_esi(
        ind.misery_index,
        ind.debt_service_ratio,
        ind.fiscal_tightness,
        ind.asset_wealth_drag,
    )


@dataclass
class DynamicEnvironment:
    """Mutable environment vector E(t) updated each quarter by state actions & shocks."""

    quarter_idx: int
    label: str
    external_pressure: float  # 0..1 (tariffs, tech bans, geopolitical friction)
    external_demand: float  # 0..1 (global export & capital appetite)
    proxy_stress: float  # 0..1 (youth jobs, LGFV fiscal gap, private capex caution)
    counterpart_pain: float  # 0..1 (foreign supply-chain pain induced by rare-earth/market counter-measures)
    months_to_cycle_node: float  # countdown to 5-year planning / leadership transition node
    trauma_active: bool = False
    unmodeled_shock_note: str = ""
    # Economic stress & "Phoenix-Man" frontstage-vs-backstage ledgers:
    economic_stress_index: float = 0.45      # 0..1 synthesized ESI (ref=0.45 tight balance)
    real_cushion: float = 0.62               # 0..1 backstage household/private balance-sheet cushion
    face_narrative_score: float = 76.0       # 0..100 frontstage "still rich & solid" face score
    internal_extraction: float = 0.42        # 0..1 austerity/fee/tax extraction pushed inward
    external_face_generosity: float = 0.52   # 0..1 frontstage costly signaling ("打肿脸充胖子")

    def copy(self) -> "DynamicEnvironment":
        return DynamicEnvironment(**self.__dict__)


@dataclass
class ActionVector:
    """4-dimensional sovereign behavioral output A(t) in [0, 1]."""

    domestic_control: float  # regulatory tightening, anti-leverage, risk containment
    industrial_mobilization: float  # state subsidies, tech self-reliance, infrastructure push
    external_counterstrike: float  # export controls (rare earths/minerals), reciprocal tariffs
    tactical_openness: float  # visa/market concessions, truce willingness, private sector stimulus


@dataclass
class QuarterShock:
    """Optional scenario shock injected at a specific quarter."""

    quarter_idx: int
    delta_external_pressure: float = 0.0
    delta_external_demand: float = 0.0
    delta_proxy_stress: float = 0.0
    trauma_active: bool = False
    note: str = ""
    delta_esi: float = 0.0


@dataclass
class FineGrainedShock:
    """Human-intuitive geopolitical & macro shock specification.

    All percentage sliders are mapped into bounded physical environment deltas:
    - tariff_shock (0..100): punitive tariffs pushing external pressure up & export demand down
    - tech_embargo (0..100): chip/tech cutoffs; >= 50 triggers '卡脖子' trauma red-line gate
    - geopolitical_friction (0..100): border/maritime tensions amplifying security pressure
    - global_demand_shift (-50..+50): world economic boom or recession demand swing
    - domestic_stress_shock (-30..+60): youth employment / local fiscal debt pressure shock
    - start_quarter (1..19): 1-indexed quarter when shock hits (1 = 2026Q2)
    - duration_quarters (1..8): how many consecutive quarters the shock persists
    """

    tariff_shock: float = 0.0
    tech_embargo: float = 0.0
    geopolitical_friction: float = 0.0
    global_demand_shift: float = 0.0
    domestic_stress_shock: float = 0.0
    start_quarter: int = 2
    duration_quarters: int = 1


def compile_fine_grained_shocks(spec: FineGrainedShock) -> List[QuarterShock]:
    """Translate intuitive real-world sliders into quarterly simulation shocks."""
    dur = max(1, min(8, int(spec.duration_quarters)))
    start_q = max(1, min(19, int(spec.start_quarter)))

    # Spread multi-quarter shocks gently so sustained pressure compounds realistically
    scale = 1.0 / (dur ** 0.65)
    total_ext_p = (
        0.35 * (max(0.0, spec.tariff_shock) / 100.0)
        + 0.45 * (max(0.0, spec.tech_embargo) / 100.0)
        + 0.40 * (max(0.0, spec.geopolitical_friction) / 100.0)
    )
    total_ext_d = (
        (spec.global_demand_shift / 100.0) * 0.70
        - 0.25 * (max(0.0, spec.tariff_shock) / 100.0)
    )
    total_dom_s = (
        (spec.domestic_stress_shock / 100.0) * 0.85
        + 0.12 * (max(0.0, spec.tariff_shock) / 100.0)
    )
    total_esi_delta = (
        0.18 * (max(0.0, spec.tariff_shock) / 100.0)
        - 0.22 * (spec.global_demand_shift / 100.0)
        + 0.30 * (spec.domestic_stress_shock / 100.0)
    )
    trauma = spec.tech_embargo >= 50.0 or spec.geopolitical_friction >= 70.0

    parts = []
    if spec.tariff_shock > 0:
        parts.append(f"关税冲击{spec.tariff_shock:.0f}%")
    if spec.tech_embargo > 0:
        parts.append(f"技术断供{spec.tech_embargo:.0f}%{'(触发卡脖子红线)' if spec.tech_embargo >= 50 else ''}")
    if spec.geopolitical_friction > 0:
        parts.append(f"地缘摩擦{spec.geopolitical_friction:.0f}%")
    if abs(spec.global_demand_shift) > 0:
        parts.append(f"外需变动{spec.global_demand_shift:+.0f}%")
    if abs(spec.domestic_stress_shock) > 0:
        parts.append(f"内压变动{spec.domestic_stress_shock:+.0f}%")
    summary = "、".join(parts) if parts else "无额外外部脉冲"

    shocks: List[QuarterShock] = []
    for offset in range(dur):
        q_idx = start_q + offset
        if q_idx > 19:
            break
        shocks.append(
            QuarterShock(
                quarter_idx=q_idx,
                delta_external_pressure=round(total_ext_p * scale, 4),
                delta_external_demand=round(total_ext_d * scale, 4),
                delta_proxy_stress=round(total_dom_s * scale, 4),
                trauma_active=trauma,
                note=f"{summary}（持续第 {offset + 1}/{dur} 季）" if parts else "",
                delta_esi=round(total_esi_delta * scale, 4),
            )
        )
    return shocks


@dataclass
class LoopStepRecord:
    """Full audit record for one closed-loop quarter."""

    quarter_idx: int
    label: str
    m_cycle: float
    env_before: DynamicEnvironment
    action: ActionVector
    env_after: DynamicEnvironment
    # Realized quarterly outcome metrics (0..1):
    security_payoff: float
    economic_health: float
    predicted_net_payoff: float
    actual_net_payoff: float
    surprise_gap: float
    attribution_layer: str
    attribution_reason: str
    traits_snapshot: Dict[str, float] = field(default_factory=dict)
    effective_ocean: Dict[str, float] = field(default_factory=dict)
    economic_stress_index: float = 0.45
    real_cushion: float = 0.62
    face_narrative_score: float = 76.0
    face_reality_scissors: float = 0.14
    internal_extraction: float = 0.42
    external_face_generosity: float = 0.52


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def compute_effective_traits(traits: TraitParameters, env: DynamicEnvironment) -> Dict[str, float]:
    """Delegate State Effective OCEAN modulation to the shared engine."""
    return compute_effective_ocean(traits, env.economic_stress_index, env.real_cushion)


def compute_phoenix_compensation(traits: TraitParameters, env: DynamicEnvironment) -> Tuple[float, float]:
    """Delegate Compensatory Status Signaling & Asymmetric Extraction to the shared engine."""
    return compute_asymmetric_extraction_signaling(
        traits, env.economic_stress_index, env.real_cushion, env.trauma_active
    )


def decide_action(traits: TraitParameters, env: DynamicEnvironment) -> Tuple[ActionVector, float, float]:
    """Compute 4D ActionVector A(t) from Effective Trait x Polity Tide x DynamicEnvironment."""
    m_cycle = compute_polity_tide(traits.alpha, traits.tau_months, env.months_to_cycle_node)
    eff = compute_effective_traits(traits, env)
    ext_face, ext_in = compute_phoenix_compensation(traits, env)

    o_eff = eff["O_eff"]
    c_eff = eff["C_eff"]
    a_eff = eff["A_eff"]
    n_eff = eff["N_eff"]

    # 1. Domestic control: driven by effective C, Polity Tide, internal stress & extraction grip,
    #    tempered when fiscal/employment stress gets dangerously high (exhaustion brake!).
    exhaustion_brake = max(0.0, env.proxy_stress - 0.72) * 1.35
    control_raw = (
        0.55 * c_eff * m_cycle
        + 0.42 * traits.beta_stress * env.proxy_stress
        + 0.18 * ext_in
        - 0.35 * o_eff
        - exhaustion_brake
    )
    domestic_control = _sigmoid(2.4 * (control_raw - 0.44))

    # 2. Industrial mobilization: ISTJ patriarch's core reflex against tech trauma & stress,
    #    now constrained by a real Budget Brake when ESI is tight (unless trauma overrides ROI).
    trauma_boost = 0.45 if env.trauma_active else 0.0
    budget_brake = max(0.0, env.economic_stress_index - 0.52) * (0.18 if env.trauma_active else 0.58)
    mobilization_raw = (
        0.50 * c_eff
        + 0.45 * traits.gamma_external * env.external_pressure
        + 0.35 * traits.beta_stress * env.proxy_stress
        + trauma_boost
        - budget_brake
        - 0.10
    )
    industrial_mobilization = _sigmoid(2.3 * (mobilization_raw - 0.78))

    # 3. External counterstrike: triggered by external pressure x Effective Neuroticism x Trauma Gate
    cr_cushion = (traits.implicit_credibility - traits.explicit_credibility) / 100.0
    counter_gate = 1.50 if env.trauma_active else 1.0
    counter_raw = (
        traits.gamma_external * env.external_pressure * (0.50 + 0.50 * n_eff) * counter_gate
        + 0.35 * cr_cushion
        - 0.25 * a_eff
        - 0.20 * env.counterpart_pain
    )
    external_counterstrike = _sigmoid(2.8 * (counter_raw - 0.42))

    # 4. Tactical openness: driven by Effective Openness, external demand, frontstage face,
    #    and Crisis-Induced Reform pressure when real_cushion falls critically low.
    crisis_reform_push = max(0.0, 0.36 - env.real_cushion) * 0.90
    open_raw = (
        0.65 * o_eff
        + 0.42 * env.external_demand
        + 0.52 * max(0.0, env.proxy_stress - 0.58)
        + 0.28 * env.counterpart_pain
        + 0.14 * ext_face
        + crisis_reform_push
        - 0.40 * (1.0 if env.trauma_active else 0.0)
        - 0.20 * (m_cycle - 1.0)
    )
    tactical_openness = _sigmoid(2.5 * (open_raw - 0.54))

    action = ActionVector(
        domestic_control=round(domestic_control, 4),
        industrial_mobilization=round(industrial_mobilization, 4),
        external_counterstrike=round(external_counterstrike, 4),
        tactical_openness=round(tactical_openness, 4),
    )

    # Model's expected net payoff before seeing world feedback
    expected_payoff = _clamp(
        0.52
        + 0.18 * action.industrial_mobilization
        + 0.15 * action.tactical_openness
        - 0.18 * env.external_pressure
        - 0.20 * env.proxy_stress
    )
    return action, m_cycle, expected_payoff


def step_environment_feedback(
    traits: TraitParameters,
    env: DynamicEnvironment,
    action: ActionVector,
    next_quarter_idx: int,
    next_label: str,
    shock: QuarterShock | None = None,
) -> Tuple[DynamicEnvironment, float, float, float, str]:
    """Simulate reactive world/counterpart and domestic economy feedback for step t -> t+1.

    Captures real geopolitical & economic trade-offs:
    - External counterstrike inflicts physical pain on the rival (raising counterpart_pain),
      which initially provokes tit-for-tat friction, but once counterpart_pain > 0.62
      opens a pragmatic truce window (easing external_pressure).
    - Industrial mobilization builds long-term security payoff, but excessive control +
      mobilization without tactical openness strains fiscal budgets & private confidence.
    """
    next_env = env.copy()
    next_env.quarter_idx = next_quarter_idx
    next_env.label = next_label
    next_env.unmodeled_shock_note = ""

    # Cycle countdown advances by 3 months (wraps cleanly on 60-month 5-year cycle)
    dt = env.months_to_cycle_node - 3.0
    if dt <= 0.0:
        dt = 60.0 + dt
    next_env.months_to_cycle_node = dt

    # 1. Counterpart pain accumulation & mutual truce physics
    new_cp_pain = _clamp(
        0.72 * env.counterpart_pain + 0.45 * action.external_counterstrike - 0.10 * action.tactical_openness
    )
    next_env.counterpart_pain = round(new_cp_pain, 4)

    # Tit-for-tat vs. mutual pain truce
    if new_cp_pain > 0.62 and (action.tactical_openness > 0.25 or env.external_pressure > 0.68):
        # Counterpart feels physical mineral/supply-chain pain and accepts tactical truce
        ext_p = env.external_pressure - 0.16 - 0.10 * action.tactical_openness
        truce_note = "对手因物理反制痛感跨越阈值，被迫释出阶段性休战空间"
    else:
        ext_p = (
            0.78 * env.external_pressure
            + 0.20 * action.external_counterstrike
            - 0.12 * action.tactical_openness
            + 0.08
        )
        truce_note = ""

    # 2. Global external demand reacts to trade tension vs. openness
    ext_d = _clamp(
        0.76 * env.external_demand
        + 0.20 * action.tactical_openness
        - 0.15 * action.external_counterstrike
        + 0.07
    )

    # 3. Domestic proxy stress: realistic structural baseline floor (~0.32-0.42),
    #    stabilized by openness & demand, strained by excessive rigid control & external blockade
    fiscal_burn = 0.18 * max(0.0, action.industrial_mobilization - 0.62)
    over_control_drag = 0.24 * max(0.0, action.domestic_control - 0.62)
    relief_gain = 0.14 * action.tactical_openness + 0.08 * ext_d
    s_int = _clamp(
        0.76 * env.proxy_stress
        + 0.14 * env.external_pressure
        + fiscal_burn
        + over_control_drag
        - relief_gain
        + 0.16,
        low=0.22,
        high=0.98,
    )

    next_env.external_pressure = round(_clamp(ext_p), 4)
    next_env.external_demand = round(ext_d, 4)
    next_env.proxy_stress = round(s_int, 4)
    next_env.trauma_active = env.trauma_active and (next_env.external_pressure > 0.62)

    # Apply any scenario shock scheduled for the upcoming quarter
    if shock is not None:
        next_env.external_pressure = round(_clamp(next_env.external_pressure + shock.delta_external_pressure), 4)
        next_env.external_demand = round(_clamp(next_env.external_demand + shock.delta_external_demand), 4)
        next_env.proxy_stress = round(_clamp(next_env.proxy_stress + shock.delta_proxy_stress), 4)
        if shock.trauma_active:
            next_env.trauma_active = True
        next_env.unmodeled_shock_note = shock.note

    # Compute realized payoffs for current quarter t
    security_payoff = _clamp(
        0.48
        + 0.32 * action.industrial_mobilization
        + 0.18 * action.domestic_control
        + 0.12 * new_cp_pain
        - 0.26 * env.external_pressure
    )
    economic_health = _clamp(
        0.52
        + 0.26 * action.tactical_openness
        + 0.20 * ext_d
        - 0.34 * s_int
        - 0.18 * over_control_drag
        - 0.12 * env.external_pressure
    )
    actual_net_payoff = _clamp(0.45 * security_payoff + 0.55 * economic_health)

    # 4. Evolve Economic Stress Index (ESI) & Frontstage-vs-Backstage Ledgers
    #    Calibrated with realistic structural debt/deflation stickiness (steady-state ~0.48 ESI, ~0.55 cushion)
    ext_face, ext_in = compute_phoenix_compensation(traits, env)
    esi_delta = shock.delta_esi if shock is not None else 0.0
    new_esi = _clamp(
        0.74 * env.economic_stress_index
        + 0.18 * s_int
        + 0.10 * (1.0 - ext_d)
        + 0.10 * fiscal_burn
        - 0.11 * action.tactical_openness
        - 0.07 * economic_health
        + 0.115
        + esi_delta,
        low=0.14,
        high=0.98,
    )
    new_cushion = _clamp(
        0.76 * env.real_cushion
        + 0.22 * economic_health
        + 0.06 * ext_d
        - 0.24 * ext_in
        - 0.14 * fiscal_burn
        + 0.01,
        low=0.15,
        high=0.88,
    )
    # Frontstage narrative stays inflated if face_defense_bias is high, cracking only when cushion collapses
    cushion_crack = max(0.0, 0.34 - new_cushion) * 52.0
    target_face = (
        66.0
        + 16.0 * traits.face_defense_bias
        + 10.0 * ext_face
        - 12.0 * max(0.0, new_esi - 0.65) * (1.0 - 0.60 * traits.face_defense_bias)
        - cushion_crack
    )
    new_face = round(_clamp(0.70 * env.face_narrative_score + 0.30 * target_face, 30.0, 95.0), 1)

    next_env.economic_stress_index = round(new_esi, 4)
    next_env.real_cushion = round(new_cushion, 4)
    next_env.face_narrative_score = new_face
    next_env.internal_extraction = ext_in
    next_env.external_face_generosity = ext_face

    return next_env, round(security_payoff, 4), round(economic_health, 4), round(actual_net_payoff, 4), truce_note


def update_loop_state_and_traits(
    traits: TraitParameters,
    env_before: DynamicEnvironment,
    env_after: DynamicEnvironment,
    action: ActionVector,
    security_payoff: float,
    economic_health: float,
    expected_payoff: float,
    actual_payoff: float,
    truce_note: str,
) -> Tuple[str, str]:
    """Update Dual-Track Credibility, slow Trait plasticity, and produce Onion-Peeling log."""
    # 1. Dual-Track Credibility dynamics (medium timescale, mean-reverting friction)
    cr_int_delta = 1.6 * (security_payoff - 0.60) + 2.4 * (0.45 - env_after.proxy_stress) - 0.08 * (traits.implicit_credibility - 82.0)
    cr_ext_delta = 2.4 * (action.tactical_openness - 0.45) - 2.2 * max(0.0, action.external_counterstrike - 0.50) - 0.06 * (traits.explicit_credibility - 64.0)
    traits.implicit_credibility = round(_clamp(traits.implicit_credibility + cr_int_delta, 30.0, 95.0), 2)
    traits.explicit_credibility = round(_clamp(traits.explicit_credibility + cr_ext_delta, 20.0, 92.0), 2)

    # 2. Slow Trait Plasticity (high inertia, capped <= 10% per step, tiny learning rate)
    #    Sustained prosperity builds O and calms N; sustained economic scarcity nudges N up.
    scarcity_drift = max(0.0, env_after.economic_stress_index - 0.55) * 0.012
    o_step = (
        0.015 * (economic_health - 0.52)
        if action.tactical_openness > 0.45
        else -0.008 * max(0.0, env_before.external_pressure - 0.65) - 0.5 * scarcity_drift
    )
    n_step = 0.018 * max(0.0, env_before.external_pressure - 0.60) + scarcity_drift - 0.010 * max(0.0, security_payoff - 0.68)
    c_step = 0.010 * (security_payoff - 0.55)

    traits.openness = round(_cap_delta(traits.openness, o_step, max_ratio=0.10, low=0.20, high=0.85), 4)
    traits.neuroticism = round(_cap_delta(traits.neuroticism, n_step, max_ratio=0.10, low=0.35, high=0.95), 4)
    traits.conscientiousness = round(_cap_delta(traits.conscientiousness, c_step, max_ratio=0.10, low=0.50, high=0.98), 4)

    # 3. Onion-Peeling Attribution for quarterly surprise gap + Face-Reality Scissors check
    gap = actual_payoff - expected_payoff
    abs_gap = abs(gap)
    scissors = (env_after.face_narrative_score / 100.0) - env_after.real_cushion

    if env_after.unmodeled_shock_note:
        layer = "第一层：外部/情景突发脉冲"
        reason = (
            f"下季环境出现突发外部/系统脉冲（{env_after.unmodeled_shock_note}），"
            f"动作反馈链按真实物理约束重算，严禁直接重写性格底色。"
        )
    elif env_after.real_cushion < 0.34:
        layer = "第二层：真实缓冲垫见底触发危机倒逼改革"
        reason = (
            f"经济压力 ESI={env_after.economic_stress_index:.2f} 叠加持续非对称对内汲取（{env_after.internal_extraction:.2f}），"
            f"真实部门缓冲垫跌破耐受阈值至 {env_after.real_cushion:.2f}，倒逼表观开放回调、高成本地位信号降温。"
        )
    elif scissors > 0.36:
        layer = "第二层：信号—基本面背离警报"
        reason = (
            f"补偿性外部信号仍维持在 {env_after.face_narrative_score:.1f}、对外大方度={env_after.external_face_generosity:.2f}，"
            f"但非对称对内汲取={env_after.internal_extraction:.2f} 压低真实缓冲垫至 {env_after.real_cushion:.2f}（背离度 {scissors:.2f}）。"
        )
    elif abs_gap > 0.14 or truce_note:
        if truce_note:
            layer = "第二层：物理痛感阈值与休战反馈"
            reason = (
                f"{truce_note}；对外反制={action.external_counterstrike:.2f}、战术开放={action.tactical_openness:.2f} "
                f"共同推动下期外部压力降至 {env_after.external_pressure:.2f}。"
            )
        elif gap < -0.14:
            layer = "第二层：过度管控/财政拖累反噬"
            old_beta = traits.beta_stress
            traits.beta_stress = round(_cap_delta(traits.beta_stress, -0.02, max_ratio=0.10, low=0.35, high=0.95), 4)
            reason = (
                f"实际净收益 ({actual_payoff:.2f}) 显著低于预期 ({expected_payoff:.2f})。"
                f"因对内管控 ({action.domestic_control:.2f}) 与产业动员 ({action.industrial_mobilization:.2f}) 偏高、"
                f"挤压民间经济健康度至 {economic_health:.2f}，系统温和回调压力敏度 beta_stress "
                f"({old_beta:.3f} → {traits.beta_stress:.3f})，引导后续增加务实开放。"
            )
        else:
            layer = "第三层：正向收益慢速强化"
            reason = (
                f"安全收益 ({security_payoff:.2f}) 与经济健康 ({economic_health:.2f}) 优于预期，"
                f"正反馈慢速沉淀入双轨信用（Cr_int={traits.implicit_credibility:.1f}, Cr_ext={traits.explicit_credibility:.1f}）"
                f"及微量开放度微调。"
            )
    else:
        layer = "稳态闭环运行"
        reason = (
            f"行动向量与环境反馈吻合（偏差 {gap:+.2f}）；"
            f"Cr_int={traits.implicit_credibility:.1f}, Cr_ext={traits.explicit_credibility:.1f} 保持平稳演化。"
        )

    return layer, reason


def run_china_closed_loop(
    initial_traits: TraitParameters,
    initial_env: DynamicEnvironment,
    num_quarters: int = 20,
    shocks: List[QuarterShock] | None = None,
) -> Tuple[List[LoopStepRecord], TraitParameters]:
    """Run an N-quarter interactive closed-loop simulation for China (CHN)."""
    traits = initial_traits.copy()
    env = initial_env.copy()
    shock_map = {s.quarter_idx: s for s in (shocks or [])}
    records: List[LoopStepRecord] = []

    start_year = 2026
    for q in range(num_quarters):
        yr = start_year + q // 4
        qtr = (q % 4) + 1
        label = f"{yr}Q{qtr}"
        env.quarter_idx = q
        env.label = label

        next_yr = start_year + (q + 1) // 4
        next_qtr = ((q + 1) % 4) + 1
        next_label = f"{next_yr}Q{next_qtr}"

        eff_before = compute_effective_traits(traits, env)
        ext_face_before, ext_in_before = compute_phoenix_compensation(traits, env)
        action, m_cycle, exp_payoff = decide_action(traits, env)
        next_env, sec_payoff, eco_health, act_payoff, truce_note = step_environment_feedback(
            traits,
            env,
            action,
            next_quarter_idx=q + 1,
            next_label=next_label,
            shock=shock_map.get(q + 1),
        )
        layer, reason = update_loop_state_and_traits(
            traits,
            env,
            next_env,
            action,
            sec_payoff,
            eco_health,
            exp_payoff,
            act_payoff,
            truce_note,
        )

        scissors = round((env.face_narrative_score / 100.0) - env.real_cushion, 4)
        records.append(
            LoopStepRecord(
                quarter_idx=q,
                label=label,
                m_cycle=round(m_cycle, 3),
                env_before=env.copy(),
                action=action,
                env_after=next_env.copy(),
                security_payoff=sec_payoff,
                economic_health=eco_health,
                predicted_net_payoff=round(exp_payoff, 4),
                actual_net_payoff=act_payoff,
                surprise_gap=round(act_payoff - exp_payoff, 4),
                attribution_layer=layer,
                attribution_reason=reason,
                traits_snapshot={
                    "O": traits.openness,
                    "C": traits.conscientiousness,
                    "N": traits.neuroticism,
                    "Cr_ext": traits.explicit_credibility,
                    "Cr_int": traits.implicit_credibility,
                    "beta": traits.beta_stress,
                },
                effective_ocean=eff_before,
                economic_stress_index=env.economic_stress_index,
                real_cushion=env.real_cushion,
                face_narrative_score=env.face_narrative_score,
                face_reality_scissors=scissors,
                internal_extraction=ext_in_before,
                external_face_generosity=ext_face_before,
            )
        )
        env = next_env

    return records, traits
