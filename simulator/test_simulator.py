"""Unit and behavioral invariant tests for the China National Personality Simulator."""

from __future__ import annotations

import unittest

from simulator.benchmarks_pipeline import BENCH_CACHE_PATH, load_cached_academic_benchmarks
from simulator.bilateral_backtest import run_bilateral_backtest_and_calibration
from simulator.bilateral_engine import run_chn_usa_bilateral_game
from simulator.china_history import get_china_episodes
from simulator.china_verifier import run_china_verification_lab
from simulator.daily_system import (
    MIN_PROMOTION_N,
    decide_revision_proposal,
    propose_resolution_revision,
    run_chief_quant_review,
    run_daily_cycle,
)
from simulator.closed_loop import (
    DynamicEnvironment,
    EconomicIndicators,
    FineGrainedShock,
    QuarterShock,
    compile_fine_grained_shocks,
    compute_economic_stress_index,
    compute_effective_traits,
    compute_phoenix_compensation,
    decide_action,
    run_china_closed_loop,
)
from simulator.data_pipeline import evaluate_personality_on_objective_data
from simulator.engine import _cap_delta, compute_polity_tide, load_nation_card, run_recursive_backtest
from simulator.event_oracle import predict_black_swan_reaction
from simulator.fred_gdelt_pipeline import FRED_CACHE_PATH, GDELT_CACHE_PATH, load_cached_fred_panel, load_cached_gdelt_stream
from simulator.live_feeds import parse_event_text_to_shock
from simulator.live_forecast_loop import (
    generate_live_prediction,
    get_live_dashboard_summary,
    reset_live_state,
    resolve_prediction_and_learn,
)
from simulator.multination_panel import LAB_RESULTS_CACHE_PATH, PANEL_CACHE_PATH, load_or_run_multination_lab
from simulator.prospective_ledger import LEDGER_JSON_PATH, generate_prospective_ledger, verify_locked_ledger
from simulator.recursive_trainer import predict_behavior_from_stimulus, run_recursive_evolution
from simulator.strict_quarterly_blind_test import run_strict_zero_spoiler_test
from simulator.unified_forecaster import run_monthly_high_power_benchmarks, run_unified_benchmark_suite
from simulator.usa_verifier import run_usa_verification_lab
from simulator.walkforward_lab import run_100q_walkforward_lab, run_neutral_trait_falsification
from simulator.validation import (
    run_ablation_benchmark,
    run_parameter_calibration_sweep,
    run_walk_forward_validation,
)
from simulator.web_app import STATIC_INDEX, build_simple_alerts_payload, simulate_from_payload


class TestChinaSimulator(unittest.TestCase):
    def test_load_nation_card_matches_bible(self) -> None:
        chn = load_nation_card("CHN")
        self.assertEqual(chn.mbti_type, "ISTJ")
        self.assertAlmostEqual(chn.openness, 0.42)
        self.assertAlmostEqual(chn.conscientiousness, 0.88)
        self.assertAlmostEqual(chn.neuroticism, 0.72)
        self.assertAlmostEqual(chn.explicit_credibility, 64.0)
        self.assertAlmostEqual(chn.implicit_credibility, 82.0)

    def test_polity_tide_monotonic_decay(self) -> None:
        peak = compute_polity_tide(alpha=0.35, tau_months=12.0, delta_t_months=0.0)
        mid = compute_polity_tide(alpha=0.35, tau_months=12.0, delta_t_months=12.0)
        calm = compute_polity_tide(alpha=0.35, tau_months=12.0, delta_t_months=60.0)
        self.assertAlmostEqual(peak, 1.35)
        self.assertGreater(peak, mid)
        self.assertGreater(mid, calm)
        self.assertGreater(calm, 1.0)

    def test_ten_percent_cap_invariant(self) -> None:
        # Even if raw_delta tries to push by +0.50, _cap_delta caps at <= 10% of current value
        updated = _cap_delta(0.50, 0.50, max_ratio=0.10)
        self.assertAlmostEqual(updated, 0.55)
        updated_down = _cap_delta(0.50, -0.50, max_ratio=0.10)
        self.assertAlmostEqual(updated_down, 0.45)

    def test_historical_backtest_reduces_brier_score(self) -> None:
        chn = load_nation_card("CHN")
        episodes = get_china_episodes()
        logs, final_traits = run_recursive_backtest(chn, episodes, error_threshold=0.25)
        self.assertEqual(len(logs), 10)
        avg_init_bs = sum(l.initial_brier for l in logs) / len(logs)
        avg_post_bs = sum(l.post_brier for l in logs) / len(logs)
        self.assertLess(avg_post_bs, avg_init_bs)
        self.assertLess(avg_post_bs, 0.10)
        # Verify final parameters stayed well-bounded (no overfitting drift)
        self.assertLessEqual(abs(final_traits.openness - chn.openness), 0.15)
        self.assertLessEqual(abs(final_traits.conscientiousness - chn.conscientiousness), 0.15)

    def test_closed_loop_trauma_vs_domestic_crunch_divergence(self) -> None:
        chn = load_nation_card("CHN")
        env0 = DynamicEnvironment(
            quarter_idx=0,
            label="2026Q1",
            external_pressure=0.52,
            external_demand=0.56,
            proxy_stress=0.54,
            counterpart_pain=0.35,
            months_to_cycle_node=18.0,
        )
        esc_recs, esc_final = run_china_closed_loop(
            chn,
            env0,
            num_quarters=20,
            shocks=[QuarterShock(quarter_idx=2, delta_external_pressure=0.40, delta_external_demand=-0.18, trauma_active=True, note="Tech embargo")],
        )
        dom_recs, dom_final = run_china_closed_loop(
            chn,
            env0,
            num_quarters=20,
            shocks=[QuarterShock(quarter_idx=2, delta_proxy_stress=0.32, note="Domestic stress")],
        )
        # Trauma shock should trigger stronger external counterstrike & higher final Neuroticism
        self.assertGreater(esc_recs[2].action.external_counterstrike, dom_recs[2].action.external_counterstrike)
        self.assertGreater(esc_final.neuroticism, dom_final.neuroticism)
        # High domestic crunch should push tactical openness higher than trauma scenario
        self.assertGreater(dom_recs[3].action.tactical_openness, esc_recs[3].action.tactical_openness)

    def test_action_bounds_in_unit_interval(self) -> None:
        chn = load_nation_card("CHN")
        extreme_env = DynamicEnvironment(0, "2026Q1", 1.0, 0.0, 1.0, 0.0, 0.0, trauma_active=True)
        action, _, _ = decide_action(chn, extreme_env)
        for val in [
            action.domestic_control,
            action.industrial_mobilization,
            action.external_counterstrike,
            action.tactical_openness,
        ]:
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0)

    def test_fine_grained_shock_and_web_payload(self) -> None:
        self.assertTrue(STATIC_INDEX.exists())
        shocks = compile_fine_grained_shocks(
            FineGrainedShock(
                tariff_shock=75.0,
                tech_embargo=85.0,
                global_demand_shift=-20.0,
                start_quarter=2,
                duration_quarters=3,
            )
        )
        self.assertEqual(len(shocks), 3)
        self.assertTrue(all(s.trauma_active for s in shocks))
        self.assertEqual([s.quarter_idx for s in shocks], [2, 3, 4])

        res = simulate_from_payload(
            {
                "tariff_shock": 75,
                "tech_embargo": 85,
                "global_demand_shift": -20,
                "start_quarter": 2,
                "duration_quarters": 2,
                "openness": 0.42,
            }
        )
        self.assertEqual(len(res["records"]), 20)
        self.assertTrue(res["records"][2]["trauma_active"])
        self.assertGreater(res["records"][2]["action"]["external_counterstrike"], 0.55)
        self.assertIn("avg_security", res["summary"])
        self.assertIn("avg_economic", res["summary"])
        self.assertIn("avg_esi", res["summary"])
        self.assertIn("max_scissors", res["summary"])

    def test_economic_stress_prospect_and_scarcity_shift(self) -> None:
        chn = load_nation_card("CHN")
        wealthy_esi = compute_economic_stress_index(EconomicIndicators(0.20, 0.22, 0.20, 0.20))
        broke_esi = compute_economic_stress_index(EconomicIndicators(0.82, 0.85, 0.80, 0.82))
        self.assertLess(wealthy_esi, 0.30)
        self.assertGreater(broke_esi, 0.78)

        wealthy_env = DynamicEnvironment(0, "2026Q1", 0.45, 0.65, 0.35, 0.25, 24.0, economic_stress_index=wealthy_esi, real_cushion=0.78)
        broke_env = DynamicEnvironment(0, "2026Q1", 0.45, 0.45, 0.70, 0.25, 24.0, economic_stress_index=broke_esi, real_cushion=0.50)
        exhausted_env = DynamicEnvironment(0, "2026Q1", 0.45, 0.45, 0.70, 0.25, 24.0, economic_stress_index=broke_esi, real_cushion=0.25)

        eff_wealthy = compute_effective_traits(chn, wealthy_env)
        eff_broke = compute_effective_traits(chn, broke_env)
        eff_exhausted = compute_effective_traits(chn, exhausted_env)

        # Wealthy eases Neuroticism and expands Openness vs. broke scarcity
        self.assertLess(eff_wealthy["N_eff"], chn.neuroticism)
        self.assertGreater(eff_wealthy["O_eff"], chn.openness)
        self.assertGreater(eff_broke["N_eff"], eff_wealthy["N_eff"])
        self.assertLess(eff_broke["O_eff"], eff_wealthy["O_eff"])
        # Once real_cushion plunges below 0.34, crisis-induced reform pushes O_eff back up
        self.assertGreater(eff_exhausted["O_eff"], eff_broke["O_eff"])

    def test_status_signaling_and_extraction_divergence(self) -> None:
        chn = load_nation_card("CHN")
        stressed_env = DynamicEnvironment(0, "2026Q1", 0.55, 0.48, 0.68, 0.30, 18.0, economic_stress_index=0.80, real_cushion=0.48)
        chn_sig, chn_extract = compute_phoenix_compensation(chn, stressed_env)

        low_sig_comp = chn.copy()
        low_sig_comp.status_signaling_bias = 0.22
        low_sig_comp.extraction_tolerance = 0.38
        low_sig, low_extract = compute_phoenix_compensation(low_sig_comp, stressed_env)

        self.assertGreater(chn_sig, low_sig)
        self.assertGreater(chn_extract, low_extract)

        squeeze_payload = {
            "misery_index": 0.80,
            "debt_service_ratio": 0.82,
            "fiscal_tightness": 0.78,
            "asset_wealth_drag": 0.80,
            "domestic_stress_shock": 25,
            "duration_quarters": 3,
        }
        squeeze_res = simulate_from_payload(squeeze_payload)
        low_bias_res = simulate_from_payload({**squeeze_payload, "status_signaling_bias": 0.22, "extraction_tolerance": 0.38})
        self.assertGreater(squeeze_res["summary"]["max_scissors"], 0.25)
        self.assertGreater(squeeze_res["summary"]["max_scissors"], low_bias_res["summary"]["max_scissors"])
        self.assertGreater(squeeze_res["records"][0]["effective_ocean"]["N_eff"], chn.neuroticism)

    def test_historical_ablation_and_oos_validation(self) -> None:
        ab = run_ablation_benchmark()
        # Upgraded economic-personality model must beat legacy baseline in blind pre-event prediction
        self.assertLess(ab["upgraded"]["pre_brier"], ab["legacy"]["pre_brier"])
        self.assertLess(ab["upgraded"]["pre_logloss"], ab["legacy"]["pre_logloss"])
        self.assertGreaterEqual(ab["upgraded"]["pre_accuracy"], 0.85)
        # Specifically verify CHN-2001 (WTO) and CHN-2022 (reopening pivot) improved cleanly
        by_id = {r["episode_id"]: r for r in ab["episode_comparison"]}
        self.assertGreater(by_id["CHN-2001"]["brier_gain"], 0.10)
        self.assertGreater(by_id["CHN-2022"]["brier_gain"], 0.20)

        wf = run_walk_forward_validation()
        self.assertLess(wf["econ_oos_brier"], wf["legacy_oos_brier"])
        self.assertGreater(wf["econ_oos_accuracy"], wf["legacy_oos_accuracy"])

        cal = run_parameter_calibration_sweep()
        self.assertLess(cal["brier_spread"], 0.03)  # smooth robust basin, no brittle cliff

    def test_recursive_evolution_gate_admits_valid_and_rejects_spurious(self) -> None:
        rep = run_recursive_evolution()
        self.assertEqual(rep["corpus_size"], 28)
        self.assertGreater(rep["total_brier_reduction_pct"], 25.0)
        self.assertLess(rep["final_metrics"]["oos_brier"], rep["initial_metrics"]["oos_brier"])
        self.assertLess(rep["final_metrics"]["oos_4d_rmse"], rep["initial_metrics"]["oos_4d_rmse"])
        self.assertIn("v2_econ_scarcity_signaling", rep["accepted_theories"])
        self.assertIn("v3_rival_asymmetry", rep["accepted_theories"])
        self.assertIn("neg_ctrl_media_chatter", rep["rejected_theories"])

        # Query interface test: rival high pain + cushion depletion pushes opening > counterstrike
        truce_pred = predict_behavior_from_stimulus(
            iso_code="CHN",
            external_shock=0.58,
            rival_power_ratio=0.90,
            rival_pain=0.76,
            misery_index=0.68,
            debt_service_ratio=0.75,
            fiscal_tightness=0.76,
            asset_wealth_drag=0.70,
            real_cushion=0.30,
        )
        self.assertLess(truce_pred["hardline_probability"], 0.5)
        self.assertGreater(
            truce_pred["predicted_4d_action"]["tactical_openness"],
            truce_pred["predicted_4d_action"]["external_counterstrike"],
        )

    def test_china_25_benchmark_beats_null_hypothesis(self) -> None:
        rep = run_china_verification_lab()
        self.assertEqual(rep["episode_count"], 25)
        null_eval = rep["null_no_personality"]
        final_eval = rep["stages"][-1]
        # ISTJ Personality Tool must decisively outperform No-Personality Macro-Only Null Hypothesis
        self.assertGreater(rep["personality_advantage_brier"], 0.15)
        self.assertGreater(final_eval["accuracy"] - null_eval["accuracy"], 0.35)
        self.assertLess(final_eval["rmse_4d"], null_eval["rmse_4d"] - 0.08)
        self.assertGreaterEqual(final_eval["accuracy"], 0.80)

    def test_objective_data_pipeline_validates_personality_base(self) -> None:
        rep = evaluate_personality_on_objective_data()
        self.assertEqual(rep["episodes_tested"], 19)
        nl = rep["null_no_personality"]
        pr = rep["prior_personality_static"]
        dy = rep["calibrated_personality_dynamic_hijack"]
        # Even with zero subjective hand-scoring, Personality Base + Dynamic Rationality Fuse crushes Null
        self.assertLess(pr["brier"], nl["brier"] - 0.25)
        self.assertGreater(pr["accuracy"], nl["accuracy"] + 0.35)
        self.assertLess(dy["brier"], pr["brier"])
        self.assertGreaterEqual(dy["accuracy"], 0.75)

    def test_black_swan_event_oracle_and_live_parser(self) -> None:
        # 1. Severe chip + tariff Black Swan activates trauma red-line & hijack -> counterstrike/mobilization surge
        shock_res = predict_black_swan_reaction(
            "突发极限冲击：美方宣布全面断供AI算力芯片并加征80%关税",
            use_live_data=False,
        )
        self.assertTrue(shock_res["post_event_prediction"]["trauma_active"])
        self.assertGreater(shock_res["post_event_prediction"]["hijack_intensity"], 0.30)
        self.assertGreater(
            shock_res["post_event_prediction"]["action_4d"]["external_counterstrike"],
            shock_res["baseline_prediction"]["action_4d"]["external_counterstrike"],
        )
        self.assertGreaterEqual(len(shock_res["personality_reasoning"]), 3)

        # 2. De-escalation / truce deal event pushes tactical_openness up & hardline below 0.5
        truce_res = predict_black_swan_reaction(
            "中美欧达成关税降税休战协议并全面扩大单方面免签",
            use_live_data=False,
        )
        self.assertLess(truce_res["post_event_prediction"]["hardline_probability"], 0.50)
        self.assertGreater(
            truce_res["post_event_prediction"]["action_4d"]["tactical_openness"],
            shock_res["post_event_prediction"]["action_4d"]["tactical_openness"],
        )
        parsed_en = parse_event_text_to_shock("Total semiconductor embargo and 100% tariff shock")
        self.assertTrue(parsed_en["trauma_trigger"])
        self.assertEqual(parsed_en["tariff_shock"], 100.0)

    def test_usa_18_benchmark_beats_null_hypothesis(self) -> None:
        rep = run_usa_verification_lab()
        self.assertEqual(rep["episode_count"], 18)
        nl = rep["null_no_personality"]
        final = rep["stages"][-1]
        self.assertGreater(rep["personality_advantage_brier"], 0.18)
        self.assertLess(final["brier"], 0.08)
        self.assertGreaterEqual(final["accuracy"], 0.90)
        self.assertGreater(final["accuracy"], nl["accuracy"] + 0.40)

    def test_chn_usa_bilateral_emergent_truce_via_global_pools(self) -> None:
        blitz = run_chn_usa_bilateral_game(scenario="us_tech_tariff_blitz", num_quarters=16)
        recession = run_chn_usa_bilateral_game(scenario="global_recession_crash", num_quarters=16)
        # Blitz must trigger high mineral inflation pain AND subsequent emergent dual-brain truce
        self.assertGreater(blitz["summary"]["peak_minerals_pain"], 0.60)
        self.assertGreaterEqual(len(blitz["summary"]["clash_quarters"]), 1)
        self.assertGreaterEqual(len(blitz["summary"]["truce_quarters"]), 2)
        # Recession crash should induce emergent cooperative de-escalation without clash
        self.assertEqual(len(recession["summary"]["clash_quarters"]), 0)
        self.assertGreaterEqual(len(recession["summary"]["truce_quarters"]), 2)

    def test_bilateral_2018_2025_backtest_and_oos_calibration(self) -> None:
        rep = run_bilateral_backtest_and_calibration()
        bf, af = rep["before_calibration"], rep["after_calibration"]
        # Error-weighted calibration strictly on 2018-2023 must lower BOTH train and unseen 2024-2025 OOS Brier
        self.assertLess(af["train"]["joint_brier"], bf["train"]["joint_brier"])
        self.assertLess(af["oos"]["joint_brier"], bf["oos"]["joint_brier"])
        self.assertEqual(af["oos"]["both_accuracy"], 1.0)
        # Verify every trait adjustment strictly obeyed the <=10% single-step cap
        for adj in rep["trait_adjustments"]:
            ratio = abs(adj["after"] - adj["before"]) / max(1e-6, abs(adj["before"]))
            self.assertLessEqual(ratio, 0.101)

    def test_strict_zero_spoiler_32q_beats_all_baselines(self) -> None:
        rep = run_strict_zero_spoiler_test()
        a = rep["all_31q"]
        o = rep["oos_2024_2025"]
        self.assertEqual(a["quarters"], 31)
        self.assertEqual(o["quarters"], 8)
        # Must strictly beat Null Macro-Only, Persistence, and Base-Rate on BOTH full 31Q and unseen 2024-2025 OOS
        self.assertLess(a["brier_model"], a["brier_null_macro"] - 0.05)
        self.assertLess(a["brier_model"], a["brier_persistence"] - 0.05)
        self.assertLess(a["brier_model"], a["brier_baserate"] - 0.05)
        self.assertLess(o["brier_model"], o["brier_null_macro"] - 0.04)
        self.assertLess(o["brier_model"], o["brier_persistence"] - 0.08)
        # False Positive Rate across 20 quiet/truce quarters must remain strictly low (<= 15%)
        self.assertLessEqual(a["false_positive_rate"], 0.15)
        self.assertGreater(a["avg_prob_on_escalation"], a["avg_prob_on_quiet"] + 0.15)

    def test_100q_walkforward_bayesian_beats_baselines_significantly(self) -> None:
        rep = run_100q_walkforward_lab()
        self.assertEqual(rep["panel_quarters"], 100)
        self.assertEqual(rep["blind_walkforward_quarters"], 60)
        w60 = rep["walkforward_60q_2011_2025"]
        w32 = rep["walkforward_32q_2018_2025"]
        sig60 = rep["block_bootstrap_60q"]
        sig32 = rep["block_bootstrap_32q"]

        # Full 15-year (60Q) strict expanding-window walk-forward on real FRED data:
        # Bayesian personality model (M5a) must beat Climatology, Macro-Only, and Macro+Realism
        self.assertLess(w60["m5a_bayes_persona"]["brier"], w60["m0_climatology"]["brier"] - 0.015)
        self.assertLess(w60["m5a_bayes_persona"]["brier"], w60["m2_macro_only"]["brier"] - 0.020)
        self.assertGreater(w60["m5a_bayes_persona"]["roc_auc"], 0.65)
        self.assertTrue(sig60["m5a_vs_macro_only"]["significant_p10"])
        self.assertTrue(sig60["m5a_vs_realism"]["significant_p05"])

        # Trade/Tech War Era (32Q, 2018-2025): strong AUC (>= 0.80), BSS >= +0.30, and p < 0.05 vs all baselines
        self.assertGreater(w32["m5a_bayes_persona"]["roc_auc"], 0.80)
        self.assertGreater(w32["m5b_bayes_full"]["roc_auc"], 0.84)
        self.assertGreater(w32["m5b_bayes_full"]["bss"], 0.30)
        self.assertTrue(sig32["m5a_vs_climatology"]["significant_p05"])
        self.assertTrue(sig32["m5a_vs_macro_only"]["significant_p05"])
        self.assertTrue(sig32["m5b_vs_macro_only"]["significant_p05"])
        self.assertTrue(sig32["m5b_vs_m5a_leader_lift"]["significant_p05"])
        # Learned signs must match psychological theory (ENTP tide > 0, pain exhaustion brake < 0)
        lw = rep["latest_learned_weights"]["m5a_bayes_persona"]
        self.assertGreater(lw["entp_tide_drive"], 0.25)
        self.assertLess(lw["pain_exhaustion_brake"], -0.15)

    def test_prospective_ledger_sha256_integrity_and_bounds(self) -> None:
        self.assertTrue(LEDGER_JSON_PATH.exists())
        self.assertTrue(verify_locked_ledger())
        led = generate_prospective_ledger(lock_timestamp_utc="2026-12-29T00:00:00Z")
        # Integrity rectification: 2026Q2-Q4 must be explicitly retrospective, and locked_forecasts must be strictly future (2027Q1-2028Q2)
        self.assertEqual(len(led["retrospective_audit_2026q2_q4"]), 3)
        self.assertEqual(len(led["locked_forecasts"]), 6)
        self.assertEqual(led["locked_forecasts"][0]["quarter"], "2027Q1")
        self.assertEqual(led["locked_forecasts"][-1]["quarter"], "2028Q2")
        for row in led["locked_forecasts"]:
            self.assertTrue(row["is_strictly_future_at_lock"])
            for k in ("trade_war_tpu_prob", "geo_security_gpr_prob", "econ_policy_epu_prob"):
                self.assertGreaterEqual(row[k], 0.0)
                self.assertLessEqual(row[k], 1.0)

    def test_fred_gdelt_cache_and_pipeline_integrity(self) -> None:
        self.assertTrue(FRED_CACHE_PATH.exists())
        self.assertTrue(GDELT_CACHE_PATH.exists())
        fred = load_cached_fred_panel()
        gdelt = load_cached_gdelt_stream()
        assert fred is not None and gdelt is not None
        self.assertEqual(fred["series_loaded"], 14)
        self.assertGreaterEqual(fred["quarters_covered"], 100)
        self.assertIn("2018Q2", fred["quarterly"])
        self.assertIn("us_cpi", fred["quarterly"]["2018Q2"])
        self.assertIn("us_cn_deficit_pct_gdp", fred["quarterly"]["2018Q2"])
        self.assertGreaterEqual(gdelt["gdelt_friction_index"], 0.0)
        self.assertLessEqual(gdelt["gdelt_friction_index"], 1.0)
        self.assertGreater(gdelt["event_count"], 0)

    def test_live_multi_domain_forecast_and_onion_peeling_self_correction(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            sp = Path(tmpdir) / "live_state.json"
            reset_live_state(state_path=sp)

            # 1. All 3 policy domains produce valid bounded probabilities & domain-specific breakdowns
            p_econ = generate_live_prediction("economic_policy", "Q1财政刺激测试", "通缩与就业承压，降息空间打开", "2027-Q1", 2.0, state_path=sp)
            p_war = generate_live_prediction("war_security", "90天常态化安全监测", "无新增突发挑衅，常态化基线监测", "2027-Q1", 2.0, state_path=sp)
            p_cong = generate_live_prediction("political_congress", "2027年3月全国两会走向", "两会临近，扩内需与科技自主并行", "2027-03", 3.0, state_path=sp)

            for p in (p_econ, p_war, p_cong):
                self.assertGreater(p["p_pred"], 0.0)
                self.assertLess(p["p_pred"], 1.0)
                self.assertEqual(len(p["sha256_lock"]), 16)
            # Congress 4-axis shares must sum to ~100%
            cb = p_cong["domain_breakdown"]
            share_sum = (
                cb["security_control_share_pct"]
                + cb["tech_self_reliance_share_pct"]
                + cb["growth_demand_rescue_share_pct"]
                + cb["external_openness_share_pct"]
            )
            self.assertAlmostEqual(share_sum, 100.0, delta=0.5)
            # Calm baseline security check must stay below 0.50
            self.assertLess(p_war["p_pred"], 0.50)

            # 2. Layer-1 Exogenous Black Swan Shield: MUST NOT touch underlying personality traits!
            traits_before = get_live_dashboard_summary(state_path=sp)["trait_drift"]
            r_exo = resolve_prediction_and_learn(p_war["id"], actual_outcome=1, resolution_note="突发意外", exogenous_black_swan=True, state_path=sp)
            self.assertIn("第一层", r_exo["correction"]["onion_layer"])
            traits_after_exo = get_live_dashboard_summary(state_path=sp)["trait_drift"]
            self.assertEqual(traits_before, traits_after_exo)

            # 3. Layer-2 Domain Calibration -> then Layer-3 Persistent Residual Trait Nudge (strictly <=10% drift!)
            r_l2 = resolve_prediction_and_learn(p_cong["id"], actual_outcome=1, resolution_note="大会强硬转向", exogenous_black_swan=False, state_path=sp)
            self.assertIn("第二层", r_l2["correction"]["onion_layer"])
            p_cong2 = generate_live_prediction("political_congress", "2027年7月政治局会议", "半年度会议", "2027-07", 2.0, state_path=sp)
            r_l3 = resolve_prediction_and_learn(p_cong2["id"], actual_outcome=1, resolution_note="连续第二次强硬转向", exogenous_black_swan=False, state_path=sp)
            self.assertIn("第三层", r_l3["correction"]["onion_layer"])
            for td in get_live_dashboard_summary(state_path=sp)["trait_drift"]:
                self.assertLessEqual(abs(td["drift_pct"]), 10.01)

    def test_daily_frontstage_backstage_two_reports_and_approval_gate(self) -> None:
        import tempfile
        from pathlib import Path
        from simulator.live_forecast_loop import load_live_state

        with tempfile.TemporaryDirectory() as tmpdir:
            lsp = Path(tmpdir) / "live_state.json"
            gsp = Path(tmpdir) / "gov_state.json"
            rdir = Path(tmpdir) / "reports"

            # 1. Run daily cycle (no fabricated static paper deltas!)
            ws = run_daily_cycle(refresh_feeds=False, scan_papers=False, live_state_path=lsp, gov_state_path=gsp, reports_dir=rdir)
            self.assertIn("frontstage", ws)
            self.assertIn("backstage", ws)
            self.assertGreaterEqual(len(ws["frontstage"]["validated_forecasts"]), 4)
            self.assertGreaterEqual(len(ws["frontstage"]["open_predictions"]), 5)
            self.assertIn("每日报告一", ws["frontstage"]["forecast_report_md"])
            self.assertIn("每日报告二", ws["backstage"]["revision_report_md"])
            self.assertEqual(ws["backstage"]["pending_count"], 0)

            # 2. Resolving an event creates a PENDING_APPROVAL Shadow proposal without mutating production weights
            open_pred = ws["frontstage"]["open_predictions"][0]
            dom = open_pred["domain"]
            weights_before = dict(load_live_state(path=lsp)["domain_weights"][dom])
            wrong_y = 0 if open_pred["p_pred"] >= 0.5 else 1
            res = propose_resolution_revision(
                open_pred["id"], wrong_y, "测试落地偏差", False, live_state_path=lsp, gov_state_path=gsp
            )
            self.assertIsNotNone(res["proposal"])
            self.assertEqual(res["proposal"]["status"], "PENDING_APPROVAL")
            self.assertEqual(weights_before, load_live_state(path=lsp)["domain_weights"][dom])

            # 3. Champion/Challenger governance MUST block auto-promotion when N < MIN_PROMOTION_N (20)!
            rev = run_chief_quant_review(auto_apply=True, live_state_path=lsp, gov_state_path=gsp, reports_dir=rdir)
            self.assertEqual(rev["audit"]["proposal_audits"][0]["action"], "SHADOW_ONLY_INSUFFICIENT_N")
            self.assertFalse(rev["audit"]["proposal_audits"][0]["sufficient_n"])
            self.assertEqual(weights_before, load_live_state(path=lsp)["domain_weights"][dom])

            # 4. Explicit human decision still works cleanly
            app = decide_revision_proposal(res["proposal"]["proposal_id"], "approve", "人工确认", live_state_path=lsp, gov_state_path=gsp)
            self.assertEqual(app["proposal"]["status"], "APPROVED")
            self.assertNotEqual(weights_before, load_live_state(path=lsp)["domain_weights"][dom])

    def test_academic_benchmarks_213m_monthly_and_neutral_trait_falsification(self) -> None:
        self.assertTrue(BENCH_CACHE_PATH.exists())
        bc = load_cached_academic_benchmarks()
        assert bc is not None
        self.assertGreaterEqual(bc["quarters_covered"], 104)
        self.assertEqual(bc["extra_fred_loaded"], 10)

        # 213-month third-party objective benchmark: Monthly_JTPU must beat fitted AR(1) at p < 0.05!
        m213 = run_monthly_high_power_benchmarks()
        jtpu = m213["results"]["monthly_jtpu"]
        gpr = m213["results"]["monthly_gprc_chn"]
        self.assertGreaterEqual(jtpu["oos_months"], 210)
        self.assertLess(jtpu["multi_signal"]["brier"], jtpu["fitted_ar1"]["brier"])
        self.assertTrue(jtpu["beats_ar1_significantly"])
        self.assertGreater(jtpu["multi_signal"]["roc_auc"], 0.82)
        self.assertLess(gpr["multi_signal"]["ece"], 0.04)

        # Transparent Neutral-Trait Falsification check must run cleanly & report small single-dyad OCEAN delta
        nf = run_neutral_trait_falsification()
        self.assertLess(abs(nf["ocean_marginal_gain_60q"]), 0.02)
        self.assertIn("多国面板", nf["scientific_verdict"])

        # Unified forecaster must produce 4 live calibrated forecasts with 80% CI and dynamic Δt > 0
        suite = run_unified_benchmark_suite()
        self.assertEqual(len(suite["live_validated_forecasts"]), 4)
        for lf in suite["live_validated_forecasts"]:
            self.assertGreater(lf["dynamic_months_to_event"], 0.0)
            self.assertLessEqual(lf["ci_80_low"], lf["prob_calibrated"] + 0.05)
            self.assertGreaterEqual(lf["ci_80_high"], lf["prob_calibrated"] - 0.05)

    def test_multination_7_8_panel_falsification_and_8nation_monitor(self) -> None:
        self.assertTrue(PANEL_CACHE_PATH.exists())
        rep = load_or_run_multination_lab(force_refresh=False)
        self.assertTrue(LAB_RESULTS_CACHE_PATH.exists())

        l1 = rep["lab1_7nation_gpr"]
        l2 = rep["lab2_8nation_wui"]
        self.assertEqual(len(l1["nations"]), 7)
        self.assertEqual(len(l2["nations"]), 8)
        self.assertGreaterEqual(l1["total_country_quarters"], 700)
        self.assertGreaterEqual(l2["total_country_quarters"], 780)
        self.assertIn("SGP", l2["nations"])

        # Verify valid walk-forward, LOCO-CV, permutation placebo, and HAC trait diagnostics on both labs
        for lb in (l1, l2):
            wf = lb["walkforward"]
            self.assertGreaterEqual(wf["oos_country_quarters"], 450)
            for mk in ("climatology", "m0_ar1", "m1_macro", "m2_rivals", "m3_persona_only", "m4_full"):
                self.assertGreater(wf["metrics"][mk]["brier"], 0.05)
                self.assertLess(wf["metrics"][mk]["brier"], 0.40)
            pm = lb["permutation_placebo"]
            self.assertGreaterEqual(pm["n_permutations"], 50)
            self.assertGreater(pm["perm_p_value_m4"], 0.0)
            self.assertLessEqual(pm["perm_p_value_m4"], 1.0)
            self.assertIn("N_x_ThreatShock", lb["trait_fe_diagnostics"])
            self.assertIn("hac_se", lb["trait_fe_diagnostics"]["N_x_ThreatShock"])

        # Live 8-nation 2027Q1 monitor must include all 8 book nations with calibrated probabilities
        mon = rep["live_8nation_2027q1_monitor"]
        self.assertEqual(len(mon), 8)
        by_iso = {r["iso"]: r for r in mon}
        self.assertIsNone(by_iso["SGP"]["p_2027q1_gpr_surge"])
        self.assertGreater(by_iso["SGP"]["p_2027q1_wui_surge"], 0.05)
        self.assertLess(by_iso["SGP"]["p_2027q1_wui_surge"], 0.95)
        for iso in ("CHN", "USA", "RUS", "DEU", "JPN", "GBR", "IND"):
            self.assertGreater(by_iso[iso]["p_2027q1_gpr_surge"], 0.05)
            self.assertLess(by_iso[iso]["p_2027q1_gpr_surge"], 0.95)

    def test_simple_two_feature_alerts_and_multination_event_inquiry(self) -> None:
        # Feature 1: Trusted-source alerts payload
        al = build_simple_alerts_payload(refresh=False)
        self.assertGreaterEqual(len(al["trusted_sources"]), 4)
        self.assertEqual(len(al["alerts"]), 4)
        self.assertEqual(len(al["global_8_pulse"]), 8)
        # Alerts sorted descending by probability
        probs = [a["probability"] for a in al["alerts"]]
        self.assertEqual(probs, sorted(probs, reverse=True))

        # Feature 2: Event inquiry auto-detects non-CHN nations and returns structured forecast
        rus = predict_black_swan_reaction("俄罗斯遭遇新一轮能源制裁与卢布贬值压力", use_live_data=True, iso_code="AUTO")
        self.assertEqual(rus["nation_profile"]["iso_code"], "RUS")
        self.assertEqual(rus["nation_profile"]["mbti"], "ISTP")
        self.assertGreater(rus["post_event_prediction"]["hardline_probability"], 0.50)

        jpn = predict_black_swan_reaction("日本央行超预期加息引发日元波动", use_live_data=True, iso_code="AUTO")
        self.assertEqual(jpn["nation_profile"]["iso_code"], "JPN")
        self.assertEqual(jpn["nation_profile"]["mbti"], "ISFJ")

        # Bilingual English mode + zero technical acronyms in frontend payloads
        al_en = build_simple_alerts_payload(refresh=False, lang="en")
        self.assertEqual(al_en["lang"], "en")
        self.assertEqual(len(al_en["alerts"]), 4)
        self.assertEqual(len(al_en["global_8_pulse"]), 8)
        en_text = str(al_en["trusted_sources"]) + str(al_en["alerts"])
        for bad in ("TPU", "EPU", "GPR", "WUI", "FRED", "GDELT", "ISTJ", "ENTP"):
            self.assertNotIn(bad, en_text)

        ev_en = predict_black_swan_reaction("The US imposes an 80% tariff and AI chip ban on China", use_live_data=True, iso_code="AUTO", lang="en")
        self.assertEqual(ev_en["nation_profile"]["iso_code"], "CHN")
        self.assertEqual(ev_en["plain_judgment"]["lang"], "en")
        self.assertIn("Conservative Patriarch", ev_en["plain_judgment"]["persona_nickname"])
        self.assertGreaterEqual(len(ev_en["plain_judgment"]["likely_actions"]), 2)

        # Agent Skill CLI end-to-end check (alerts + ask with explicit agent shock overrides)
        import json as _json
        import subprocess as _sub

        r1 = _sub.run(
            ["python3", "skills/state-personas/scripts/forecast_cli.py", "alerts", "--lang", "en"],
            capture_output=True, text=True, check=True,
        )
        d1 = _json.loads(r1.stdout)
        self.assertEqual(d1["lang"], "en")
        self.assertEqual(len(d1["alerts"]), 4)

        r2 = _sub.run(
            ["python3", "skills/state-personas/scripts/forecast_cli.py", "ask", "--event", "EU switches EV tariffs to price floors under automaker pressure", "--iso", "DEU", "--tariff", "30", "--truce", "0.20", "--lang", "en"],
            capture_output=True, text=True, check=True,
        )
        d2 = _json.loads(r2.stdout)
        self.assertEqual(d2["nation_profile"]["iso_code"], "DEU")
        self.assertEqual(d2["plain_judgment"]["persona_nickname"], "Rule-Bound Engineer")

    def test_domain_specific_war_vs_trade_vs_macro_coherence(self) -> None:
        # 1. Direct hot war ("中国和台湾打起来了") MUST hit wartime survival regime (>85%) with zero tariff/consumer-stimulus nonsense
        tw_chn = predict_black_swan_reaction("中国和台湾打起来了", use_live_data=False, iso_code="AUTO", lang="zh")
        self.assertEqual(tw_chn["nation_profile"]["iso_code"], "CHN")
        self.assertTrue(tw_chn["parsed_shock"]["war_active"])
        self.assertEqual(tw_chn["plain_judgment"]["event_domain"], "kinetic_war")
        self.assertGreaterEqual(tw_chn["post_event_prediction"]["hardline_probability"], 0.85)
        self.assertGreaterEqual(tw_chn["post_event_prediction"]["action_4d"]["external_counterstrike"], 0.85)
        self.assertLessEqual(tw_chn["post_event_prediction"]["action_4d"]["tactical_openness"], 0.20)
        joined_zh = tw_chn["plain_judgment"]["headline_verdict"] + " ".join(tw_chn["plain_judgment"]["likely_actions"])
        self.assertNotIn("对等关税", joined_zh)
        self.assertNotIn("务实促消费", joined_zh)
        self.assertIn("战时", joined_zh)

        # 2. Same war viewed from Singapore (Survival CEO bystander) -> neutral safe-haven, NOT belligerent war posture!
        tw_sgp = predict_black_swan_reaction("中国和台湾打起来了", use_live_data=True, iso_code="SGP", lang="zh")
        self.assertLess(tw_sgp["post_event_prediction"]["hardline_probability"], 0.55)
        self.assertIn("中立", tw_sgp["plain_judgment"]["headline_verdict"])

        # 3. Same war viewed from USA (Rule-Breaking Entrepreneur stakeholder) -> high sanctions/deterrence + weighing costs
        tw_usa = predict_black_swan_reaction("中国和台湾打起来了", use_live_data=True, iso_code="USA", lang="zh")
        self.assertGreaterEqual(tw_usa["post_event_prediction"]["hardline_probability"], 0.72)
        self.assertIn("制裁", tw_usa["plain_judgment"]["headline_verdict"])

        # 4. Macro shock ("日本央行超预期加息") -> financial_macro domain, NO tariff/war hallucination
        jpn_rate = predict_black_swan_reaction("日本央行超预期加息", use_live_data=True, iso_code="AUTO", lang="zh")
        self.assertEqual(jpn_rate["plain_judgment"]["event_domain"], "financial_macro")
        self.assertIn("汇率", jpn_rate["plain_judgment"]["headline_verdict"])


if __name__ == "__main__":
    unittest.main()
