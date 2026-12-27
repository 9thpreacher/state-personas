"""Interactive Web UI & CLI Cockpit for the China (CHN / ISTJ) Closed-Loop Simulator."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from simulator.bilateral_backtest import run_bilateral_backtest_and_calibration
from simulator.bilateral_engine import run_chn_usa_bilateral_game
from simulator.china_verifier import run_china_verification_lab
from simulator.closed_loop import (
    DynamicEnvironment,
    EconomicIndicators,
    FineGrainedShock,
    compile_fine_grained_shocks,
    compute_economic_stress_index,
    run_china_closed_loop,
)
from simulator.data_pipeline import evaluate_personality_on_objective_data
from simulator.engine import load_nation_card
from simulator.event_oracle import predict_black_swan_reaction
from simulator.live_feeds import fetch_live_macro_snapshot, fetch_live_news_headlines
from simulator.recursive_trainer import run_recursive_evolution
from simulator.strict_quarterly_blind_test import run_strict_zero_spoiler_test
from simulator.usa_verifier import run_usa_verification_lab
from simulator.walkforward_lab import run_100q_walkforward_lab
from simulator.validation import (
    run_ablation_benchmark,
    run_parameter_calibration_sweep,
    run_walk_forward_validation,
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


def simulate_from_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run a 20-quarter China closed-loop simulation from JSON/CLI parameters."""
    traits = load_nation_card("CHN")

    # Apply optional user parameter overrides safely
    for attr, low, high in [
        ("openness", 0.15, 0.90),
        ("conscientiousness", 0.30, 0.99),
        ("neuroticism", 0.25, 0.98),
        ("alpha", 0.05, 0.95),
        ("beta_stress", 0.20, 1.00),
        ("gamma_external", 0.20, 1.00),
        ("scarcity_sensitivity", 0.05, 1.00),
        ("status_signaling_bias", 0.00, 1.00),
        ("extraction_tolerance", 0.20, 1.00),
    ]:
        if attr in payload and payload[attr] is not None:
            val = float(payload[attr])
            setattr(traits, attr, max(low, min(high, val)))

    # Accept legacy alias face_defense_bias if explicitly provided
    if "status_signaling_bias" not in payload and payload.get("face_defense_bias") is not None:
        traits.status_signaling_bias = max(0.0, min(1.0, float(payload["face_defense_bias"])))

    econ_ind = EconomicIndicators(
        misery_index=float(payload.get("misery_index", 0.42)),
        debt_service_ratio=float(payload.get("debt_service_ratio", 0.48)),
        fiscal_tightness=float(payload.get("fiscal_tightness", 0.46)),
        asset_wealth_drag=float(payload.get("asset_wealth_drag", 0.45)),
    )
    esi0 = compute_economic_stress_index(econ_ind)

    delta_t = float(payload.get("months_to_cycle_node", 18.0))
    env0 = DynamicEnvironment(
        quarter_idx=0,
        label="2026Q1",
        external_pressure=0.52,
        external_demand=0.56,
        proxy_stress=round(max(0.24, min(0.92, 0.54 + 0.30 * (esi0 - 0.45))), 4),
        counterpart_pain=0.35,
        months_to_cycle_node=max(0.0, min(60.0, delta_t)),
        trauma_active=False,
        economic_stress_index=esi0,
        real_cushion=round(max(0.24, min(0.88, 0.62 - 0.32 * (esi0 - 0.45))), 4),
        face_narrative_score=round(68.0 + 11.0 * traits.face_defense_bias, 1),
    )

    shock_spec = FineGrainedShock(
        tariff_shock=float(payload.get("tariff_shock", 0.0)),
        tech_embargo=float(payload.get("tech_embargo", 0.0)),
        geopolitical_friction=float(payload.get("geopolitical_friction", 0.0)),
        global_demand_shift=float(payload.get("global_demand_shift", 0.0)),
        domestic_stress_shock=float(payload.get("domestic_stress_shock", 0.0)),
        start_quarter=int(payload.get("start_quarter", 2)),
        duration_quarters=int(payload.get("duration_quarters", 1)),
    )
    shocks = compile_fine_grained_shocks(shock_spec)
    records, final_traits = run_china_closed_loop(traits, env0, num_quarters=20, shocks=shocks)

    return {
        "initial_esi": esi0,
        "final_traits": asdict(final_traits),
        "summary": {
            "avg_security": round(sum(r.security_payoff for r in records) / len(records), 4),
            "avg_economic": round(sum(r.economic_health for r in records) / len(records), 4),
            "avg_net": round(sum(r.actual_net_payoff for r in records) / len(records), 4),
            "avg_esi": round(sum(r.economic_stress_index for r in records) / len(records), 4),
            "max_scissors": round(max(r.face_reality_scissors for r in records), 4),
            "min_real_cushion": round(min(r.real_cushion for r in records), 4),
        },
        "records": [
            {
                "quarter_idx": r.quarter_idx,
                "label": r.label,
                "m_cycle": r.m_cycle,
                "external_pressure": r.env_before.external_pressure,
                "proxy_stress": r.env_before.proxy_stress,
                "counterpart_pain": r.env_before.counterpart_pain,
                "trauma_active": r.env_before.trauma_active,
                "economic_stress_index": r.economic_stress_index,
                "real_cushion": r.real_cushion,
                "face_narrative_score": r.face_narrative_score,
                "face_reality_scissors": r.face_reality_scissors,
                "internal_extraction": r.internal_extraction,
                "external_face_generosity": r.external_face_generosity,
                "effective_ocean": r.effective_ocean,
                "action": asdict(r.action),
                "security_payoff": r.security_payoff,
                "economic_health": r.economic_health,
                "actual_net_payoff": r.actual_net_payoff,
                "attribution_layer": r.attribution_layer,
                "attribution_reason": r.attribution_reason,
                "traits": r.traits_snapshot,
            }
            for r in records
        ],
    }


class SimulatorHTTPHandler(BaseHTTPRequestHandler):
    """Lightweight JSON + HTML handler for the local simulation cockpit."""

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep terminal output quiet

    def _send_json(self, data: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html = STATIC_INDEX.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/defaults":
            self._send_json(simulate_from_payload({}))
        elif self.path == "/api/validation":
            ab = run_ablation_benchmark()
            wf = run_walk_forward_validation()
            cal = run_parameter_calibration_sweep()
            self._send_json(
                {
                    "ablation": {
                        "legacy": ab["legacy"],
                        "upgraded": ab["upgraded"],
                        "brier_reduction_pct": ab["brier_reduction_pct"],
                        "episode_comparison": ab["episode_comparison"],
                    },
                    "walk_forward": wf,
                    "calibration": cal,
                }
            )
        elif self.path == "/api/recursive-evolution":
            self._send_json(run_recursive_evolution())
        elif self.path == "/api/china-verify":
            rep = run_china_verification_lab()
            rep["optimized_traits"] = asdict(rep["optimized_traits"])
            self._send_json(rep)
        elif self.path == "/api/objective-test":
            self._send_json(evaluate_personality_on_objective_data())
        elif self.path == "/api/live-feeds":
            self._send_json(
                {
                    "macro": fetch_live_macro_snapshot(),
                    "news": fetch_live_news_headlines(limit=8),
                }
            )
        elif self.path == "/api/usa-verify":
            rep = run_usa_verification_lab()
            rep["optimized_traits"] = asdict(rep["optimized_traits"])
            self._send_json(rep)
        elif self.path == "/api/bilateral-backtest":
            rep = run_bilateral_backtest_and_calibration()
            rep["calibrated_chn"] = asdict(rep["calibrated_chn"])
            rep["calibrated_usa"] = asdict(rep["calibrated_usa"])
            self._send_json(rep)
        elif self.path == "/api/strict-blind-test":
            self._send_json(run_strict_zero_spoiler_test())
        elif self.path == "/api/walkforward-100q":
            self._send_json(run_100q_walkforward_lab())
        else:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path not in ("/api/simulate", "/api/predict-event", "/api/bilateral"):
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
            return
        if self.path == "/api/bilateral":
            scenario = str(payload.get("scenario", "us_tech_tariff_blitz"))
            quarters = int(payload.get("num_quarters", 16))
            self._send_json(run_chn_usa_bilateral_game(scenario=scenario, num_quarters=max(8, min(24, quarters))))
            return
        if self.path == "/api/predict-event":
            event_text = str(payload.get("event_text", "")).strip()
            if not event_text:
                self._send_json({"error": "event_text is required"}, status=HTTPStatus.BAD_REQUEST)
                return
            use_live = bool(payload.get("use_live_data", True))
            dt = float(payload.get("months_to_cycle_node", 16.0))
            self._send_json(predict_black_swan_reaction(event_text, use_live_data=use_live, months_to_cycle_node=dt))
            return
        result = simulate_from_payload(payload)
        self._send_json(result)


def run_cli(args: argparse.Namespace) -> None:
    payload = {
        "tariff_shock": args.tariff,
        "tech_embargo": args.tech,
        "geopolitical_friction": args.geo,
        "global_demand_shift": args.demand,
        "domestic_stress_shock": args.domestic,
        "start_quarter": args.start,
        "duration_quarters": args.duration,
        "months_to_cycle_node": args.dt,
        "misery_index": args.misery,
        "debt_service_ratio": args.dsr,
        "fiscal_tightness": args.fiscal,
        "asset_wealth_drag": args.asset,
        "status_signaling_bias": args.status_bias,
    }
    res = simulate_from_payload(payload)
    ft = res["final_traits"]
    sm = res["summary"]
    print(f"=== 中国 (ISTJ) 精细化冲击与经济压力闭环推演 ===")
    print(
        f"外部冲击: 关税={args.tariff}% | 断供={args.tech}% | 地缘={args.geo}% | 外需={args.demand:+}% | "
        f"初始ESI={res['initial_esi']:.2f} (痛苦={args.misery:.2f}, 偿债={args.dsr:.2f}, 财政紧={args.fiscal:.2f}, 资产={args.asset:.2f}) | 地位信号偏置={args.status_bias:.2f}"
    )
    print(
        f"期末基线: O={ft['openness']:.3f}, C={ft['conscientiousness']:.3f}, N={ft['neuroticism']:.3f} | "
        f"平均ESI={sm['avg_esi']:.2f} | 最大信号-基本面背离={sm['max_scissors']:.2f} | 最低缓冲垫={sm['min_real_cushion']:.2f}"
    )
    print(f"平均表现: 安全收益={sm['avg_security']:.3f} | 经济健康={sm['avg_economic']:.3f} | 综合净收益={sm['avg_net']:.3f}")
    print("-" * 108)
    for r in res["records"]:
        a = r["action"]
        eff = r["effective_ocean"]
        t_flag = "[红线]" if r["trauma_active"] else "      "
        print(
            f"{r['label']} {t_flag} | ESI={r['economic_stress_index']:.2f} 表N={eff['N_eff']:.2f} 表O={eff['O_eff']:.2f} | "
            f"信号={r['face_narrative_score']:.0f} 缓冲={r['real_cushion']*100:.0f} (背离={r['face_reality_scissors']:+.2f}) "
            f"外示={r['external_face_generosity']:.2f} 汲取={r['internal_extraction']:.2f} | "
            f"反={a['external_counterstrike']:.2f} 开={a['tactical_openness']:.2f} | {r['attribution_layer']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="China National Personality Interactive Simulator (Web & CLI)")
    parser.add_argument("--cli", action="store_true", help="Run in terminal CLI mode instead of starting Web server")
    parser.add_argument("--port", type=int, default=8765, help="Web UI port (default 8765)")
    parser.add_argument("--tariff", type=float, default=0.0, help="Punitive tariff shock 0-100%")
    parser.add_argument("--tech", type=float, default=0.0, help="Tech/chip embargo 0-100% (>=50 triggers trauma)")
    parser.add_argument("--geo", type=float, default=0.0, help="Geopolitical friction 0-100%")
    parser.add_argument("--demand", type=float, default=0.0, help="Global demand shift -50 to +50%")
    parser.add_argument("--domestic", type=float, default=0.0, help="Domestic youth/fiscal stress shock -30 to +60%")
    parser.add_argument("--start", type=int, default=2, help="Shock start quarter index (1-16)")
    parser.add_argument("--duration", type=int, default=1, help="Shock duration in quarters (1-8)")
    parser.add_argument("--dt", type=float, default=18.0, help="Initial months to 5-year political node (0-54)")
    parser.add_argument("--misery", type=float, default=0.42, help="Macro misery index 0.1-0.95")
    parser.add_argument("--dsr", type=float, default=0.48, help="BIS debt-service ratio stress 0.1-0.95")
    parser.add_argument("--fiscal", type=float, default=0.46, help="Fiscal tightness 0.1-0.95")
    parser.add_argument("--asset", type=float, default=0.45, help="Asset & wealth drag 0.1-0.95")
    parser.add_argument("--status-bias", "--face-bias", dest="status_bias", type=float, default=0.70, help="Compensatory status signaling bias 0-1")
    parser.add_argument("--event", type=str, default="", help="Predict reaction & ISTJ reasoning for a Black Swan event text")
    args = parser.parse_args()

    if args.event:
        res = predict_black_swan_reaction(args.event, use_live_data=True, months_to_cycle_node=args.dt)
        p_post = res["post_event_prediction"]
        a4 = p_post["action_4d"]
        print(f"=== 中国 (ISTJ) 突发事件/黑天鹅响应预测 ===")
        print(f"输入事件: {res['event_text']}")
        print(f"数据源态: {res['data_feed_status']['mode']} | 识别冲击标签: {', '.join(res['parsed_shock']['matched_tags'])}")
        print(f"总体姿态: {p_post['stance_label']} (强硬概率 {res['baseline_prediction']['hardline_probability']:.1%} → {p_post['hardline_probability']:.1%})")
        print(f"状态指标: ESI={p_post['esi']:.2f} | 真实缓冲={p_post['real_cushion']:.2f} | 创伤红线={p_post['trauma_active']} | 理智熔断={p_post['hijack_intensity']:.2f}")
        print(f"4D 动作 : 管控={a4['domestic_control']:.2f} | 动员={a4['industrial_mobilization']:.2f} | 反制={a4['external_counterstrike']:.2f} | 开放={a4['tactical_openness']:.2f}")
        print("-" * 92)
        for line in res["personality_reasoning"]:
            print(line)
        return

    if args.cli:
        run_cli(args)
        return

    server = ThreadingHTTPServer(("127.0.0.1", args.port), SimulatorHTTPHandler)
    print(f"China Personality Simulator Web UI running at: http://127.0.0.1:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
