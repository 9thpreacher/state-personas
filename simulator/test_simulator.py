"""Unit and behavioral invariant tests for the China National Personality Simulator."""

from __future__ import annotations

import unittest

from simulator.china_history import get_china_episodes
from simulator.china_verifier import run_china_verification_lab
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
from simulator.live_feeds import parse_event_text_to_shock
from simulator.recursive_trainer import predict_behavior_from_stimulus, run_recursive_evolution
from simulator.validation import (
    run_ablation_benchmark,
    run_parameter_calibration_sweep,
    run_walk_forward_validation,
)
from simulator.web_app import STATIC_INDEX, simulate_from_payload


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


if __name__ == "__main__":
    unittest.main()
