"""Cybernetic Personality Engine & Recursive Onion-Peeling Attribution."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

from simulator.models import (
    AttributionLog,
    EnvironmentState,
    HistoricalEpisode,
    TraitParameters,
)


def load_nation_card(iso_code: str, bible_path: Path | None = None) -> TraitParameters:
    """Load initial National Personality Card from shared 00-bible/nation-cards.json."""
    if bible_path is None:
        bible_path = Path(__file__).resolve().parent.parent / "00-bible" / "nation-cards.json"
    with bible_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    for nation in data["nations"]:
        if nation["iso_code"].upper() == iso_code.upper():
            ocean = nation["ocean"]
            cred = nation["credibility"]
            rhythm = nation["circadian_rhythm"]
            econ_prof = nation.get("economic_stress_profile", {})
            return TraitParameters(
                iso_code=nation["iso_code"],
                name_zh=nation["name_zh"],
                mbti_type=nation["mbti_type"],
                openness=float(ocean["openness"]),
                conscientiousness=float(ocean["conscientiousness"]),
                extraversion=float(ocean["extraversion"]),
                agreeableness=float(ocean["agreeableness"]),
                neuroticism=float(ocean["neuroticism"]),
                explicit_credibility=float(cred["explicit"]),
                implicit_credibility=float(cred["implicit"]),
                alpha=float(rhythm["alpha"]),
                tau_months=float(rhythm["tau_months"]),
                beta_stress=float(rhythm["beta_stress_sensitivity"]),
                gamma_external=float(rhythm["gamma_external_sensitivity"]),
                scarcity_sensitivity=float(econ_prof.get("scarcity_sensitivity", 0.65)),
                status_signaling_bias=float(
                    econ_prof.get("status_signaling_bias", econ_prof.get("face_defense_bias", 0.70))
                ),
                extraction_tolerance=float(econ_prof.get("extraction_tolerance", 0.72)),
                veto_concentration=float(
                    {"CHN": 0.88, "USA": 0.45, "RUS": 0.90, "GBR": 0.58, "DEU": 0.30, "JPN": 0.42, "IND": 0.46, "SGP": 0.86}.get(
                        nation["iso_code"].upper(), 0.60
                    )
                ),
                rival_sensitivity=float(econ_prof.get("rival_sensitivity", 0.55)),
                fx_openness_vulnerability=float(
                    {"CHN": 0.52, "USA": 0.22, "RUS": 0.48, "GBR": 0.62, "DEU": 0.50, "JPN": 0.65, "IND": 0.70, "SGP": 0.72}.get(
                        nation["iso_code"].upper(), 0.55
                    )
                ),
                policy_inertia=float(
                    {"CHN": 0.32, "USA": 0.24, "DEU": 0.58, "JPN": 0.52}.get(nation["iso_code"].upper(), 0.35)
                ),
            )
    raise ValueError(f"Nation ISO code '{iso_code}' not found in {bible_path}")


def compute_polity_tide(alpha: float, tau_months: float, delta_t_months: float) -> float:
    """Compute Political Circadian Rhythm / Polity Tide multiplier M_cycle(t)."""
    dt = max(0.0, delta_t_months)
    return 1.0 + alpha * math.exp(-dt / max(0.5, tau_months))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, val))


def compute_esi(
    misery_index: float,
    debt_service_ratio: float,
    fiscal_tightness: float,
    asset_wealth_drag: float,
) -> float:
    """Compute weighted 4-factor Economic Stress Index (ESI) in [0, 1]."""
    raw = (
        0.30 * _clamp(misery_index)
        + 0.25 * _clamp(debt_service_ratio)
        + 0.25 * _clamp(fiscal_tightness)
        + 0.20 * _clamp(asset_wealth_drag)
    )
    return round(_clamp(raw), 4)


def compute_effective_ocean(
    traits: TraitParameters,
    esi: float,
    real_cushion: float,
) -> Dict[str, float]:
    """Modulate baseline Trait OCEAN into State Effective OCEAN under economic stress.

    Implements Prospect Theory (asymmetric ~2x loss slope above reference ESI=0.45),
    Scarcity Mindset (cognitive bandwidth compression of O/A under cash strain), and
    Crisis-Induced Reform (Drazen & Grilli pragmatic pivot once real_cushion < 0.34).
    """
    esi_ref = 0.45
    diff = esi - esi_ref
    s = traits.scarcity_sensitivity

    if diff <= 0.0:
        gain_cushion = abs(diff) * s
        o_eff = _clamp(traits.openness + 0.22 * gain_cushion, 0.15, 0.92)
        c_eff = traits.conscientiousness
        a_eff = _clamp(traits.agreeableness + 0.18 * gain_cushion, 0.15, 0.90)
        n_eff = _clamp(traits.neuroticism - 0.24 * gain_cushion, 0.20, 0.96)
    else:
        loss_pain = (diff ** 0.85) * 1.45 * s
        crisis_pivot = max(0.0, 0.34 - real_cushion) * 1.50
        o_eff = _clamp(traits.openness - 0.22 * loss_pain + crisis_pivot, 0.15, 0.90)
        c_eff = _clamp(
            traits.conscientiousness + 0.08 * loss_pain - 0.15 * max(0.0, 0.34 - real_cushion),
            0.35,
            0.98,
        )
        a_eff = _clamp(traits.agreeableness - 0.20 * loss_pain + 0.12 * crisis_pivot, 0.12, 0.88)
        n_eff = _clamp(traits.neuroticism + 0.26 * loss_pain, 0.25, 0.98)

    return {
        "O_eff": round(o_eff, 4),
        "C_eff": round(c_eff, 4),
        "A_eff": round(a_eff, 4),
        "N_eff": round(n_eff, 4),
    }


def compute_asymmetric_extraction_signaling(
    traits: TraitParameters,
    esi: float,
    real_cushion: float,
    trauma_active: bool,
) -> Tuple[float, float]:
    """Compute Compensatory Status Signaling vs. Asymmetric Inward Fiscal Extraction.

    Grounded in Spence (1973) Costly Signaling, Sivanathan & Pettit (2010) Compensatory
    Status Signaling under status threat, and Selectorate asymmetric fiscal extraction.
    """
    bias = traits.status_signaling_bias
    esi_excess = max(0.0, esi - 0.42)
    signal_collapse = max(0.0, 0.34 - real_cushion) * 1.35

    outward_signaling = _clamp(
        0.38 * traits.agreeableness
        + 0.32 * bias
        + bias * esi_excess * 0.62
        - signal_collapse
        - 0.16 * (1.0 if trauma_active else 0.0)
    )

    extraction_cap = max(0.25, traits.extraction_tolerance)
    raw_extraction = (
        0.26
        + 0.52 * max(0.0, esi - 0.35)
        + 0.44 * max(0.0, outward_signaling - 0.40) * bias
        - 0.28 * max(0.0, 0.36 - real_cushion)
    )
    inward_extraction = _clamp(raw_extraction * (0.65 + 0.35 * extraction_cap))
    return round(outward_signaling, 4), round(inward_extraction, 4)


def predict_control_response(
    traits: TraitParameters,
    env: EnvironmentState,
    use_hindsight: bool = False,
    use_economic_model: bool = True,
) -> Tuple[float, float, Dict[str, float]]:
    """Predict probability of hardline/control-oriented sovereign response.

    Implements nonlinear Trait x Economic-State x Polity Tide x Environment interaction:
    - When use_economic_model=True: ESI shifts Trait -> Effective OCEAN via Prospect &
      Scarcity Psychology, adds Asymmetric Inward Extraction pressure, and activates
      Drazen-Grilli Crisis-Induced Reform when real_cushion falls below tolerance (<0.34).
    - Setting use_economic_model=False isolates the legacy pre-ESI baseline for A/B ablation.
    """
    m_cycle = compute_polity_tide(traits.alpha, traits.tau_months, env.months_to_cycle_node)

    if use_economic_model:
        esi = compute_esi(
            env.misery_index,
            env.debt_service_ratio,
            env.fiscal_tightness,
            env.asset_wealth_drag,
        )
        eff = compute_effective_ocean(traits, esi, env.real_cushion)
        outward_sig, inward_ext = compute_asymmetric_extraction_signaling(
            traits, esi, env.real_cushion, env.trauma_trigger
        )
        o_val, c_val, a_val, n_val = eff["O_eff"], eff["C_eff"], eff["A_eff"], eff["N_eff"]
        # Crisis-induced reform pressure surges when real-sector cushion breaches bottom (<0.35)
        crisis_reform_pivot = max(0.0, 0.36 - env.real_cushion) * (4.2 + 2.8 * max(0.0, esi - 0.50))
        extraction_term = 0.42 * max(0.0, inward_ext - 0.35)
        # Fiscal slack limits pure spending mobilization when tight without trauma, while low DSR enables stimulus
        fiscal_slack_boost = 0.24 * max(0.0, 0.40 - env.fiscal_tightness) - 0.22 * max(0.0, env.fiscal_tightness - 0.58)
    else:
        esi = 0.45
        outward_sig, inward_ext = 0.50, 0.40
        o_val, c_val, a_val, n_val = traits.openness, traits.conscientiousness, traits.agreeableness, traits.neuroticism
        crisis_reform_pivot = 0.0
        extraction_term = 0.0
        fiscal_slack_boost = 0.0

    # Layer 1: Baseline or Effective trait control-vigilance setpoint
    trait_vigilance = (
        0.55 * c_val
        + 0.40 * n_val
        - 0.45 * o_val
        - 0.25 * a_val
    )

    # Layer 2: Polity Tide amplifies vigilance
    trait_cycle_term = trait_vigilance * m_cycle

    # Internal Proxy Stress (optionally including hindsight unobserved pain)
    s_int = env.proxy_stress + (env.unobserved_proxy_stress if use_hindsight else 0.0)
    s_int = min(1.3, max(0.0, s_int))

    # Relief / pragmatic pivot pressure (only visible post-audit if unmodeled)
    relief = env.structural_relief_signal if use_hindsight else 0.0

    # External shock + trauma red-line gate
    e_ext = env.external_shock + (env.unmodeled_black_swan if use_hindsight else 0.0)
    e_ext = min(1.3, max(0.0, e_ext))
    trauma_gate = 1.65 if env.trauma_trigger else 1.0

    stress_term = traits.beta_stress * s_int * (0.40 + 0.60 * c_val)
    external_term = traits.gamma_external * e_ext * (0.50 + 0.50 * n_val) * trauma_gate
    credibility_cushion = 0.25 * ((traits.implicit_credibility - traits.explicit_credibility) / 100.0)
    relief_term = 1.45 * relief

    # Logistic calibration centered around balanced decision threshold
    logit = 2.6 * (
        trait_cycle_term
        + 0.85 * stress_term
        + 0.95 * external_term
        + credibility_cushion
        + extraction_term
        + fiscal_slack_boost
        - crisis_reform_pivot
        - relief_term
        - 0.92
    )
    prob = _sigmoid(logit)

    breakdown = {
        "m_cycle": m_cycle,
        "esi": esi,
        "outward_signaling": outward_sig,
        "inward_extraction": inward_ext,
        "crisis_reform_pivot": crisis_reform_pivot,
        "trait_cycle_term": trait_cycle_term,
        "stress_term": stress_term,
        "external_term": external_term,
        "credibility_cushion": credibility_cushion,
        "relief_term": relief_term,
        "logit": logit,
    }
    return prob, m_cycle, breakdown


def predict_multidimensional_response(
    traits: TraitParameters,
    env: EnvironmentState,
    active_theories: set[str] | None = None,
    theory_weights: Dict[str, float] | None = None,
    use_hindsight: bool = False,
    use_dynamic_hijack: bool = False,
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """Modular scientific predictor outputting both binary stance probability and 4D actions.

    Supports step-by-step recursive theory selection over:
      - v1_base_ocean (always active)
      - v2_econ_scarcity_signaling (ESI + Prospect/Scarcity + Status Signaling + Cushion Pivot)
      - v3_rival_asymmetry (Keohane-Nye power asymmetry + Fearon rival pain/cycle)
      - v4_global_financial_cycle (Rey 2015 USD liquidity squeeze)
      - v5_veto_and_momentum (Tsebelis veto concentration + Status-Quo momentum)
      - neg_ctrl_media_chatter (negative-control noise feature expected to fail OOS gate)
    Optional `use_dynamic_hijack=True` activates Yerkes-Dodson / Amygdala Hijack temperature
    scaling: when composite stress breaches the trait's rationality fuse, dominant survival
    or security axes hijack attention weights and suppress secondary ROI/concession terms.
    """
    theories = active_theories if active_theories is not None else {
        "v1_base_ocean",
        "v2_econ_scarcity_signaling",
        "v3_rival_asymmetry",
        "v4_global_financial_cycle",
        "v5_veto_and_momentum",
    }
    w = theory_weights or {}
    use_econ = "v2_econ_scarcity_signaling" in theories

    base_prob, m_cycle, bd = predict_control_response(
        traits, env, use_hindsight=use_hindsight, use_economic_model=use_econ
    )
    logit = bd["logit"]
    esi = bd["esi"]
    inward_ext = bd["inward_extraction"]
    outward_sig = bd["outward_signaling"]
    eff = compute_effective_ocean(traits, esi, env.real_cushion) if use_econ else {
        "O_eff": traits.openness,
        "C_eff": traits.conscientiousness,
        "A_eff": traits.agreeableness,
        "N_eff": traits.neuroticism,
    }

    # --- Modular Theory Additions ---
    rival_truce_term = 0.0
    rival_asymmetry_push = 0.0
    if "v3_rival_asymmetry" in theories:
        w_rival = w.get("rival_weight", traits.rival_sensitivity)
        # High rival pain / external truce window opens concessions; rival asymmetry shapes deterrence
        rival_truce_term = w_rival * 3.10 * max(0.0, env.rival_pain - 0.42)
        asym_log = math.log(max(0.25, min(4.0, env.rival_power_ratio)))
        rival_asymmetry_push = w_rival * 0.55 * asym_log * env.external_shock
        logit += -rival_truce_term + 0.35 * rival_asymmetry_push

    # When no trauma red line is breached, high Compensatory Status Signaling can express as
    # outward openness concessions (e.g., unilateral visa-free / market-access signaling)
    if use_econ and not env.trauma_trigger:
        logit -= 1.35 * max(0.0, outward_sig - 0.48)

    gfc_pressure = 0.0
    if "v4_global_financial_cycle" in theories:
        w_gfc = w.get("gfc_weight", traits.fx_openness_vulnerability)
        gfc_pressure = w_gfc * 1.45 * max(0.0, env.global_liquidity_squeeze - 0.38)
        logit += gfc_pressure

    if "v5_veto_and_momentum" in theories:
        w_mom = w.get("inertia_weight", traits.policy_inertia)
        # Tsebelis Veto Players: centralized systems pivot more sharply; multi-veto coalitions dampen swings
        concentration_gain = 0.72 + 0.45 * traits.veto_concentration
        momentum_shift = w_mom * 1.40 * (env.prior_action_stance - 0.50)
        logit = logit * concentration_gain + momentum_shift

    if "neg_ctrl_media_chatter" in theories:
        # Deliberate overfitting trap: noise term shifting logit with high variance
        w_noise = w.get("noise_weight", 1.85)
        logit += w_noise * (env.spurious_noise_signal - 0.50)

    # Optional Dynamic Rationality Fuse (Amygdala Hijack / Softmax Attention Reallocation)
    hijack_intensity = 0.0
    if use_dynamic_hijack:
        rationality_fuse = 0.62 + 0.16 * (1.0 - traits.neuroticism)
        peak_stimulus = max(
            env.external_shock * (1.20 if env.trauma_trigger else 0.90),
            env.proxy_stress * traits.beta_stress,
            esi,
        )
        if peak_stimulus > rationality_fuse or env.trauma_trigger or env.real_cushion < 0.34:
            hijack_intensity = _clamp((peak_stimulus - rationality_fuse) * 2.4 + (0.35 if env.trauma_trigger else 0.0))
            if env.trauma_trigger or (env.external_shock > 0.70 and env.real_cushion >= 0.34):
                # Security/Honor hijack: amplifies security trauma & suppresses economic/truce brakes
                logit = logit * (1.0 + 0.55 * hijack_intensity) + 0.65 * hijack_intensity
            elif env.real_cushion < 0.34:
                # Cashflow survival hijack: collapses ideological/status brakes -> sharp pragmatic pivot
                logit -= 1.10 * hijack_intensity * max(0.0, 0.36 - env.real_cushion) * 4.0

    prob_hardline = _sigmoid(logit)

    # --- Predict 4D Sovereign Behavior Vector (calibrated dynamic range) ---
    # 1. Domestic control: C_eff, Polity Tide, inward extraction, GFC capital defense, minus crisis reform
    ctrl_raw = (
        0.55 * eff["C_eff"] * m_cycle
        + 0.45 * traits.beta_stress * env.proxy_stress
        + 0.28 * inward_ext
        + 0.40 * gfc_pressure
        - 0.32 * eff["O_eff"]
        - 0.65 * max(0.0, 0.36 - env.real_cushion)
    )
    domestic_control = _sigmoid(3.1 * (ctrl_raw - 0.56))

    # 2. Industrial mobilization: strong C, low fiscal tightness OR trauma override, external/internal demand shock
    trauma_boost = 0.52 if env.trauma_trigger else 0.0
    budget_slack = 0.55 * max(0.0, 0.46 - env.fiscal_tightness) - 0.30 * max(0.0, env.fiscal_tightness - 0.58)
    mob_raw = (
        0.48 * eff["C_eff"]
        + 0.48 * traits.gamma_external * env.external_shock
        + 0.42 * traits.beta_stress * env.proxy_stress
        + trauma_boost
        + (budget_slack if (use_econ and not env.trauma_trigger) else 0.0)
        - 0.12
    )
    industrial_mobilization = _sigmoid(3.0 * (mob_raw - 0.72))

    # 3. External counterstrike: external shock x N_eff x Trauma x asymmetric leverage - rival pain truce
    trauma_mult = 1.55 if env.trauma_trigger else 1.0
    counter_raw = (
        traits.gamma_external * env.external_shock * (0.48 + 0.52 * eff["N_eff"]) * trauma_mult
        + 0.32 * max(0.0, rival_asymmetry_push)
        - 0.20 * eff["A_eff"]
        - 0.42 * rival_truce_term
    )
    external_counterstrike = _sigmoid(3.2 * (counter_raw - 0.42))

    # 4. Tactical openness: inverse of hardline logit + crisis reform push + rival pain truce + status signaling
    open_raw = (
        0.60 * eff["O_eff"]
        + 0.38 * outward_sig
        + 0.72 * max(0.0, 0.36 - env.real_cushion)
        + 0.42 * rival_truce_term
        - 0.42 * (1.0 if env.trauma_trigger else 0.0)
        - 0.25 * max(0.0, gfc_pressure)
        - 0.28 * max(0.0, logit * 0.25)
    )
    tactical_openness = _sigmoid(3.1 * (open_raw - 0.48))

    action_4d = {
        "domestic_control": round(domestic_control, 4),
        "industrial_mobilization": round(industrial_mobilization, 4),
        "external_counterstrike": round(external_counterstrike, 4),
        "tactical_openness": round(tactical_openness, 4),
    }
    bd.update(
        {
            "final_logit": logit,
            "rival_truce_term": rival_truce_term,
            "rival_asymmetry_push": rival_asymmetry_push,
            "gfc_pressure": gfc_pressure,
            "hijack_intensity": round(hijack_intensity, 4),
        }
    )
    return prob_hardline, action_4d, bd


def _cap_delta(current_val: float, raw_delta: float, max_ratio: float = 0.10, low: float = 0.05, high: float = 0.98) -> float:
    """Enforce the 10% single-step cap rule from Onion-Peeling Bayesian Attribution."""
    max_step = max(0.01, abs(current_val) * max_ratio)
    clipped = max(-max_step, min(max_step, raw_delta))
    return max(low, min(high, current_val + clipped))


def run_recursive_backtest(
    initial_traits: TraitParameters,
    episodes: List[HistoricalEpisode],
    error_threshold: float = 0.25,
    use_economic_model: bool = True,
) -> Tuple[List[AttributionLog], TraitParameters]:
    """Run chronological backtest with recursive Onion-Peeling Bayesian learning.

    Returns:
        logs: Step-by-step attribution & prediction records.
        final_traits: Calibrated TraitParameters after the historical sequence.
    """
    traits = initial_traits.copy()
    logs: List[AttributionLog] = []
    consecutive_calm_drift = 0  # Tracks repeated directional errors across calm episodes

    for ep in episodes:
        # 1. Pre-event forward prediction using current learned parameters & visible env only
        p_init, m_cycle, _ = predict_control_response(
            traits, ep.observed_env, use_hindsight=False, use_economic_model=use_economic_model
        )
        err = abs(p_init - ep.actual_outcome)
        brier_init = (p_init - ep.actual_outcome) ** 2

        deltas: Dict[str, float] = {}
        triggered = err > error_threshold

        if not triggered:
            consecutive_calm_drift = 0
            onion_layer = "无须修正（预测命中）"
            reason = (
                f"模型事前预测强硬/管控概率为 {p_init:.1%}，实际结果匹配（{'强硬管控/干预' if ep.actual_outcome == 1 else '开放让步/松绑'}）。"
                f"误差仅 {err:.2f}（低于 {error_threshold:.2f} 警报阈值），性格基线与周期参数保持锁定。"
            )
            p_post = p_init
        else:
            # Strict outer-to-inner Onion-Peeling Bayesian Attribution
            env = ep.observed_env
            p_after_l1, _, _ = predict_control_response(
                traits, env, use_hindsight=True, use_economic_model=use_economic_model
            )
            err_after_hindsight = abs(p_after_l1 - ep.actual_outcome)

            # Layer 1: Check unmodeled external black swan / mutual shock
            if abs(env.unmodeled_black_swan) >= 0.20 and err_after_hindsight < err - 0.10:
                onion_layer = "第一层：外部黑天鹅（不改性格）"
                direction_txt = "突发外部升级冲击" if env.unmodeled_black_swan > 0 else "突发外部缓和/对手眨眼退让"
                reason = (
                    f"事前预测概率 {p_init:.1%} 与现实偏差 {err:.2f}。剥开第一层外因发现："
                    f"漏计了外部事件突变（{direction_txt}，未建模外部变化 {env.unmodeled_black_swan:+.2f}）。"
                    f"依据洋葱剥皮铁律，仅补全外部事件库，严禁篡改国家底层性格。校准后预测为 {p_after_l1:.1%}。"
                )
                p_post = p_after_l1

            # Layer 2: Check hidden Proxy Stress Indicators or Polity Tide distortion
            elif (env.unobserved_proxy_stress >= 0.15 or env.structural_relief_signal >= 0.20):
                onion_layer = "第二层：重估代理指标与政体潮汐"
                old_beta = traits.beta_stress
                old_alpha = traits.alpha

                # Modulate stress coupling slightly based on whether stress triggered intervention (+1) or forced pivot (-1)
                beta_step = 0.04 * ep.driver_polarity
                traits.beta_stress = _cap_delta(traits.beta_stress, beta_step, max_ratio=0.10, low=0.20, high=1.0)
                deltas["beta_stress"] = round(traits.beta_stress - old_beta, 4)

                # If near political milestone, calibrate Polity Tide sensitivity slightly
                if env.months_to_cycle_node <= traits.tau_months:
                    alpha_step = 0.03 * ep.driver_polarity
                    traits.alpha = _cap_delta(traits.alpha, alpha_step, max_ratio=0.10, low=0.10, high=0.95)
                    deltas["alpha"] = round(traits.alpha - old_alpha, 4)

                p_post, _, _ = predict_control_response(
                    traits, env, use_hindsight=True, use_economic_model=use_economic_model
                )
                reason = (
                    f"事前预测 {p_init:.1%} 出现显著偏差（误差 {err:.2f}）。排查第一层外部因素后，"
                    f"在第二层定位到真实原因：{ep.true_driver_hint.rstrip('。')}。"
                    f"因此优先校准内部压力敏度 beta_stress（{old_beta:.3f} → {traits.beta_stress:.3f}）"
                    + (f" 与政体潮汐振幅 alpha（{old_alpha:.3f} → {traits.alpha:.3f}）" if "alpha" in deltas else "")
                    + "，底层 OCEAN 人格暂不大幅改动。"
                )

                # Check if residual error STILL remains high -> allow guarded Layer 3 Bayesian nudge
                if abs(p_post - ep.actual_outcome) > 0.28:
                    consecutive_calm_drift += 1
                    onion_layer = "第二层 + 第三层（10% 封顶贝叶斯微调）"
                    _apply_layer3_trait_update(traits, ep, deltas)
                    p_post, _, _ = predict_control_response(
                        traits, env, use_hindsight=True, use_economic_model=use_economic_model
                    )
                    reason += (
                        f" 因补齐代理指标后仍有残差，触发第三层受控贝叶斯微调（单步严格限制 ≤10%），"
                        f"修正后预测概率收敛至 {p_post:.1%}。"
                    )
            else:
                # Layer 3: Direct residual drift -> capped <=10% Bayesian trait calibration
                consecutive_calm_drift += 1
                onion_layer = "第三层：性格基线贝叶斯微调（≤10% 步长）"
                _apply_layer3_trait_update(traits, ep, deltas)
                p_post, _, _ = predict_control_response(
                    traits, env, use_hindsight=True, use_economic_model=use_economic_model
                )
                reason = (
                    f"排除外部黑天鹅与周期代理指标遮蔽后（误差 {err:.2f}），确认为底层响应权重微偏："
                    f"{ep.true_driver_hint.rstrip('。')}。触发第三层贝叶斯微调（单次变动严格不超过原值 10%），"
                    f"更新后预测校准至 {p_post:.1%}。"
                )

        brier_post = (p_post - ep.actual_outcome) ** 2
        logs.append(
            AttributionLog(
                episode_id=ep.episode_id,
                year_label=ep.year_label,
                title=ep.title,
                initial_prob=p_init,
                post_revision_prob=p_post,
                actual_outcome=ep.actual_outcome,
                initial_brier=brier_init,
                post_brier=brier_post,
                m_cycle=m_cycle,
                triggered_attribution=triggered,
                onion_layer=onion_layer,
                revision_reason=reason,
                param_deltas=deltas,
                snapshot_after={
                    "O": round(traits.openness, 4),
                    "C": round(traits.conscientiousness, 4),
                    "A": round(traits.agreeableness, 4),
                    "N": round(traits.neuroticism, 4),
                    "Cr_ext": round(traits.explicit_credibility, 2),
                    "Cr_int": round(traits.implicit_credibility, 2),
                    "beta_stress": round(traits.beta_stress, 4),
                    "alpha": round(traits.alpha, 4),
                },
            )
        )

    return logs, traits


def _apply_layer3_trait_update(
    traits: TraitParameters,
    ep: HistoricalEpisode,
    deltas: Dict[str, float],
) -> None:
    """Apply <=10% Bayesian step adjustment to OCEAN & Dual-Track Credibility."""
    old_o, old_c, old_n = traits.openness, traits.conscientiousness, traits.neuroticism
    old_crext, old_crint = traits.explicit_credibility, traits.implicit_credibility

    if ep.driver_polarity < 0:
        # Pragmatic opening / tactical concession -> slightly higher Openness, slightly lower rigid N
        traits.openness = _cap_delta(traits.openness, 0.04, max_ratio=0.10)
        traits.neuroticism = _cap_delta(traits.neuroticism, -0.04, max_ratio=0.10)
        traits.explicit_credibility = _cap_delta(traits.explicit_credibility, 3.0, max_ratio=0.10, low=10, high=99)
    else:
        # Unexpected domestic tightening / control enforcement -> higher C & N vigilance
        traits.conscientiousness = _cap_delta(traits.conscientiousness, 0.04, max_ratio=0.10)
        traits.neuroticism = _cap_delta(traits.neuroticism, 0.05, max_ratio=0.10)
        traits.implicit_credibility = _cap_delta(traits.implicit_credibility, 2.5, max_ratio=0.10, low=10, high=99)

    if abs(traits.openness - old_o) > 1e-6:
        deltas["O"] = round(traits.openness - old_o, 4)
    if abs(traits.conscientiousness - old_c) > 1e-6:
        deltas["C"] = round(traits.conscientiousness - old_c, 4)
    if abs(traits.neuroticism - old_n) > 1e-6:
        deltas["N"] = round(traits.neuroticism - old_n, 4)
    if abs(traits.explicit_credibility - old_crext) > 1e-6:
        deltas["Cr_ext"] = round(traits.explicit_credibility - old_crext, 2)
    if abs(traits.implicit_credibility - old_crint) > 1e-6:
        deltas["Cr_int"] = round(traits.implicit_credibility - old_crint, 2)
