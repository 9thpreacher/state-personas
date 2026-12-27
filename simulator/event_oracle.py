"""Black-Swan / Event Reaction Predictor & Personality-Based Causal Reasoner.

Takes ANY real-time headline or hypothetical Black Swan event -> updates China's
current objective state -> predicts both immediate 4D action shifts and 8-quarter
trajectory -> produces a structured psychological/personality causal explanation.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List

from simulator.closed_loop import (
    DynamicEnvironment,
    FineGrainedShock,
    compile_fine_grained_shocks,
    run_china_closed_loop,
)
from simulator.engine import (
    compute_asymmetric_extraction_signaling,
    compute_effective_ocean,
    compute_esi,
    load_nation_card,
    predict_multidimensional_response,
)
from simulator.live_feeds import fetch_live_macro_snapshot, parse_event_text_to_shock
from simulator.models import EnvironmentState


def _get_calibrated_chn_traits():
    traits = load_nation_card("CHN")
    traits.openness = 0.462
    traits.neuroticism = 0.648
    traits.scarcity_sensitivity = 0.585
    return traits


def _build_personality_reasoning(
    event_text: str,
    parsed: Dict[str, Any],
    base_env: EnvironmentState,
    post_env: EnvironmentState,
    base_prob: float,
    post_prob: float,
    base_4d: Dict[str, float],
    post_4d: Dict[str, float],
    bd_post: Dict[str, float],
    eff_post: Dict[str, float],
    out_sig: float,
    in_ext: float,
) -> List[str]:
    """Generate clear Chinese psychological & institutional reasoning from ISTJ traits."""
    reasons: List[str] = []
    esi = bd_post["esi"]
    hijack = bd_post.get("hijack_intensity", 0.0)

    # 1. Baseline economic mood & effective personality
    if esi > 0.58:
        o_phrase = (
            f"但因真实缓冲垫已逼近低位（{post_env.real_cushion:.2f}），反而倒逼出实用主义松绑弹性，表观开放度升至 O_eff={eff_post['O_eff']:.2f}"
            if eff_post["O_eff"] >= 0.462
            else f"试错开放弹性同步压缩至 O_eff={eff_post['O_eff']:.2f}"
        )
        mood_desc = (
            f"当前中国宏观经济压力指数处于偏紧区间（ESI={esi:.2f} > 0.45 参照点），"
            f"受前景理论“损失厌恶”影响，模型测得当下表观危机敏感度已从校准基线 0.65 上浮至 N_eff={eff_post['N_eff']:.2f}；{o_phrase}。"
        )
    elif esi < 0.40:
        mood_desc = f"当前经济压力温和（ESI={esi:.2f}），手头余粮相对宽裕，心态更从容（N_eff={eff_post['N_eff']:.2f}, O_eff={eff_post['O_eff']:.2f}）。"
    else:
        mood_desc = f"当前处于紧平衡区间（ESI={esi:.2f}），按标准的 ISTJ 工程严父基线运行。"
    reasons.append(f"【当下心理起跑线】{mood_desc}")

    # 2. Specific nerve triggered by the Black Swan / Event
    if post_env.trauma_trigger:
        reasons.append(
            f"【触发创伤红线与理智熔断（熔断强度 {hijack:.2f}）】事件“{event_text}”直接命中主权安全或核心技术“卡脖子”禁忌。"
            f"依据创伤翻转机制与杏仁核注意力劫持，ISTJ 人格会瞬间关闭短期商业 ROI 算账，把全局权重压倒性地集中到“安全保底与自主替代”上："
            f"产业备胎动员从 {base_4d['industrial_mobilization']:.2f} 跃升至 {post_4d['industrial_mobilization']:.2f}，"
            f"对外非对称反制从 {base_4d['external_counterstrike']:.2f} 跃升至 {post_4d['external_counterstrike']:.2f}，"
            f"务实开放意愿则急缩至 {post_4d['tactical_openness']:.2f}。"
        )
    elif parsed["delta_truce_window"] > 0.15:
        reasons.append(
            f"【外部台阶触发实用主义算账窗口】事件向边界黑箱释出了明显缓和/谈判窗口（+{parsed['delta_truce_window']:.2f}）。"
            f"在未踩到安全红线的前提下，经 47 年历史校准的 ISTJ 体系具有强实用主义弹性（O=0.462）："
            f"高尽责基线优先锁定确定性现金流，务实开放/合作倾向从 {base_4d['tactical_openness']:.2f} 上升至 {post_4d['tactical_openness']:.2f}，"
            f"强硬对抗概率回落至 {post_prob:.1%}。"
        )
    elif post_env.real_cushion < 0.34:
        reasons.append(
            f"【内部缓冲垫逼近底线引发“危机倒逼松绑”】叠加该事件冲击后，真实部门缓冲垫降至 {post_env.real_cushion:.2f}（低于 0.34 临界线）。"
            f"根据 Drazen & Grilli 危机倒逼改革机制，过度刚性压制会进一步抽干民间现金流，系统反而会抑制单纯高压管控（{post_4d['domestic_control']:.2f}），"
            f"转而抬升务实开放与托底意愿（{post_4d['tactical_openness']:.2f}）先保基本盘现金流。"
        )
    else:
        reasons.append(
            f"【补偿性地位信号与非对称汲取均衡】事件未直接破防安全红线，但推高了周期与外部压力。"
            f"在 status_signaling_bias=0.70 驱动下，系统维持对外示范信号（outward_signaling={out_sig:.2f}），"
            f"同时依托高秩序基线（C=0.880）温和收紧对内财政与风控汲取（inward_extraction={in_ext:.2f}），"
            f"对内管控保持在 {post_4d['domestic_control']:.2f}。"
        )

    # 3. Overall stance delta summary
    delta_p = post_prob - base_prob
    direction = "偏向强硬管控 / 动员反制" if post_prob >= 0.5 else "偏向务实开放 / 阶段休战"
    reasons.append(
        f"【综合决策结论】事件落地后，模型预测中国总体响应姿态由强硬概率 {base_prob:.1%} 变为 {post_prob:.1%}（净变动 {delta_p:+.1%}），"
        f"整体判断为「{direction}」。建议重点跟踪事件落地后 3–4 个季度对手供应链痛感与国内财政现金流的反馈拐点。"
    )
    return reasons


def predict_black_swan_reaction(
    event_text: str,
    use_live_data: bool = True,
    months_to_cycle_node: float = 16.0,
) -> Dict[str, Any]:
    """Predict immediate 4D reaction, 8-quarter cascade, and ISTJ personality explanation."""
    traits = _get_calibrated_chn_traits()
    snapshot_info = (
        fetch_live_macro_snapshot()
        if use_live_data
        else {
            "mode": "cached_baseline",
            "live_sources": [],
            "fallback_fields": [],
            "raw_snapshot": {},
            "normalized_env": asdict(fetch_live_macro_snapshot()["normalized_env"]) if False else None,
        }
    )
    if not use_live_data:
        from simulator.data_pipeline import CHINA_RAW_MACRO_SERIES, raw_macro_to_env
        raw = CHINA_RAW_MACRO_SERIES["CHN-2025B"]
        base_env = raw_macro_to_env(raw)
        snapshot_info = {
            "mode": "cached_baseline",
            "fetched_at_utc": "offline-baseline",
            "live_sources": [],
            "raw_snapshot": asdict(raw),
            "normalized_env": asdict(base_env),
        }
    else:
        base_env = EnvironmentState(**snapshot_info["normalized_env"])

    base_env.months_to_cycle_node = max(0.0, min(60.0, float(months_to_cycle_node)))
    parsed = parse_event_text_to_shock(event_text)

    # Apply parsed black-swan event onto current baseline EnvironmentState
    post_env = EnvironmentState(**base_env.__dict__)
    post_env.external_shock = round(max(0.05, min(1.0, base_env.external_shock + parsed["delta_external_shock"])), 4)
    post_env.rival_pain = round(max(0.05, min(1.0, base_env.rival_pain + parsed["delta_truce_window"])), 4)
    post_env.global_liquidity_squeeze = round(max(0.10, min(1.0, base_env.global_liquidity_squeeze + parsed["delta_gfc"])), 4)
    dom_shift = parsed["domestic_stress_shock"] / 100.0
    post_env.misery_index = round(max(0.10, min(0.98, base_env.misery_index + 0.65 * dom_shift)), 4)
    post_env.proxy_stress = round(max(0.15, min(0.98, base_env.proxy_stress + 0.70 * dom_shift)), 4)
    post_env.real_cushion = round(max(0.16, min(0.88, base_env.real_cushion - 0.55 * dom_shift - 0.25 * max(0.0, parsed["delta_external_shock"]))), 4)
    post_env.trauma_trigger = bool(base_env.trauma_trigger or parsed["trauma_trigger"])

    active_theories = {"v1_base_ocean", "v2_econ_scarcity_signaling", "v3_rival_asymmetry", "v4_global_financial_cycle"}
    base_prob, base_4d, _ = predict_multidimensional_response(
        traits, base_env, active_theories=active_theories, use_dynamic_hijack=True
    )
    post_prob, post_4d, bd_post = predict_multidimensional_response(
        traits, post_env, active_theories=active_theories, use_dynamic_hijack=True
    )

    esi_post = compute_esi(
        post_env.misery_index,
        post_env.debt_service_ratio,
        post_env.fiscal_tightness,
        post_env.asset_wealth_drag,
    )
    eff_post = compute_effective_ocean(traits, esi_post, post_env.real_cushion)
    out_sig, in_ext = compute_asymmetric_extraction_signaling(
        traits, esi_post, post_env.real_cushion, post_env.trauma_trigger
    )

    reasoning = _build_personality_reasoning(
        event_text,
        parsed,
        base_env,
        post_env,
        base_prob,
        post_prob,
        base_4d,
        post_4d,
        bd_post,
        eff_post,
        out_sig,
        in_ext,
    )

    # Also project 8 quarters forward via closed-loop engine
    dyn0 = DynamicEnvironment(
        quarter_idx=0,
        label="当下起跑",
        external_pressure=base_env.external_shock,
        external_demand=0.52,
        proxy_stress=base_env.proxy_stress,
        counterpart_pain=base_env.rival_pain,
        months_to_cycle_node=base_env.months_to_cycle_node,
        trauma_active=False,
        economic_stress_index=compute_esi(
            base_env.misery_index,
            base_env.debt_service_ratio,
            base_env.fiscal_tightness,
            base_env.asset_wealth_drag,
        ),
        real_cushion=max(0.36, base_env.real_cushion + 0.16),
        face_narrative_score=round(68.0 + 11.0 * traits.status_signaling_bias, 1),
    )
    shocks = compile_fine_grained_shocks(
        FineGrainedShock(
            tariff_shock=parsed["tariff_shock"],
            tech_embargo=parsed["tech_embargo"],
            geopolitical_friction=parsed["geopolitical_friction"],
            global_demand_shift=parsed["global_demand_shift"],
            domestic_stress_shock=parsed["domestic_stress_shock"],
            start_quarter=1,
            duration_quarters=2,
        )
    )
    cascade_recs, _ = run_china_closed_loop(traits, dyn0, num_quarters=8, shocks=shocks)

    return {
        "event_text": event_text,
        "data_feed_status": {
            "mode": snapshot_info["mode"],
            "fetched_at_utc": snapshot_info["fetched_at_utc"],
            "live_sources": snapshot_info.get("live_sources", []),
        },
        "parsed_shock": parsed,
        "baseline_prediction": {
            "hardline_probability": round(base_prob, 4),
            "action_4d": base_4d,
        },
        "post_event_prediction": {
            "hardline_probability": round(post_prob, 4),
            "stance_label": "强硬管控 / 动员反制为主" if post_prob >= 0.5 else "务实开放 / 阶段缓和为主",
            "action_4d": post_4d,
            "esi": esi_post,
            "real_cushion": post_env.real_cushion,
            "trauma_active": post_env.trauma_trigger,
            "hijack_intensity": bd_post.get("hijack_intensity", 0.0),
            "effective_ocean": eff_post,
        },
        "personality_reasoning": reasoning,
        "forward_8q_cascade": [
            {
                "label": r.label,
                "external_pressure": r.env_before.external_pressure,
                "counterpart_pain": r.env_before.counterpart_pain,
                "esi": r.economic_stress_index,
                "real_cushion": r.real_cushion,
                "action": asdict(r.action),
                "attribution_layer": r.attribution_layer,
            }
            for r in cascade_recs
        ],
    }
