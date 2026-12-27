"""2027-2029 China (CHN) Multi-Scenario Simulation & Comparative Chart Generator.

Seeds initial state from objective late-2025/2026 macro series via `raw_macro_to_env`,
applies the 47-year calibrated CHN posterior traits, and runs 4 distinct 2027-2029
macro/geopolitical scenarios over 16 quarters (2026Q1 - 2029Q4, shocks hitting 2027Q1).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from simulator.closed_loop import (
    DynamicEnvironment,
    FineGrainedShock,
    LoopStepRecord,
    compile_fine_grained_shocks,
    run_china_closed_loop,
)
from simulator.data_pipeline import CHINA_RAW_MACRO_SERIES, raw_macro_to_env
from simulator.engine import load_nation_card


def build_2026_objective_baseline() -> Tuple[Any, DynamicEnvironment]:
    """Build 47-year calibrated CHN traits and objective 2026 starting environment."""
    traits = load_nation_card("CHN")
    traits.openness = 0.462
    traits.neuroticism = 0.648
    traits.scarcity_sensitivity = 0.585

    obj_env = raw_macro_to_env(CHINA_RAW_MACRO_SERIES["CHN-2025B"])
    esi0 = round(
        0.30 * obj_env.misery_index
        + 0.25 * obj_env.debt_service_ratio
        + 0.25 * obj_env.fiscal_tightness
        + 0.20 * obj_env.asset_wealth_drag,
        4,
    )
    env0 = DynamicEnvironment(
        quarter_idx=0,
        label="2026Q1",
        external_pressure=0.48,
        external_demand=0.52,
        proxy_stress=obj_env.proxy_stress,
        counterpart_pain=0.42,
        months_to_cycle_node=18.0,
        trauma_active=False,
        economic_stress_index=esi0,
        real_cushion=max(0.36, obj_env.real_cushion + 0.16),  # calibrated scale alignment for 2026 start
        face_narrative_score=round(68.0 + 11.0 * traits.status_signaling_bias, 1),
    )
    return traits, env0


def run_all_2027_scenarios() -> Dict[str, Dict[str, Any]]:
    traits, env0 = build_2026_objective_baseline()

    specs = {
        "A_baseline_truce": (
            "剧本A：脆弱休战与温和化债基准",
            FineGrainedShock(
                tariff_shock=0.0,
                tech_embargo=0.0,
                geopolitical_friction=0.0,
                global_demand_shift=0.0,
                domestic_stress_shock=0.0,
                start_quarter=4,  # 2027Q1
                duration_quarters=1,
            ),
        ),
        "B_extreme_tech_tariff": (
            "剧本B：2027极限关税80%+芯片断供85%（创伤触发）",
            FineGrainedShock(
                tariff_shock=80.0,
                tech_embargo=85.0,
                geopolitical_friction=35.0,
                global_demand_shift=-25.0,
                domestic_stress_shock=15.0,
                start_quarter=4,  # 2027Q1
                duration_quarters=3,
            ),
        ),
        "C_internal_deflation_squeeze": (
            "剧本C：外压温和但内需通缩与财政化债持续挤压",
            FineGrainedShock(
                tariff_shock=10.0,
                tech_embargo=15.0,
                geopolitical_friction=10.0,
                global_demand_shift=-10.0,
                domestic_stress_shock=45.0,
                start_quarter=4,  # 2027Q1
                duration_quarters=3,
            ),
        ),
        "D_external_boom_domestic_relief": (
            "剧本D：全球外需回暖+直达民生减负修复缓冲垫",
            FineGrainedShock(
                tariff_shock=0.0,
                tech_embargo=0.0,
                geopolitical_friction=0.0,
                global_demand_shift=30.0,
                domestic_stress_shock=-25.0,
                start_quarter=4,  # 2027Q1
                duration_quarters=3,
            ),
        ),
    }

    outputs: Dict[str, Dict[str, Any]] = {}
    for key, (title, shock_spec) in specs.items():
        shocks = compile_fine_grained_shocks(shock_spec)
        records, final_traits = run_china_closed_loop(traits, env0, num_quarters=16, shocks=shocks)
        outputs[key] = {
            "title": title,
            "records": records,
            "final_traits": final_traits,
            "avg_esi": round(sum(r.economic_stress_index for r in records) / len(records), 4),
            "avg_sec": round(sum(r.security_payoff for r in records) / len(records), 4),
            "avg_eco": round(sum(r.economic_health for r in records) / len(records), 4),
            "avg_net": round(sum(r.actual_net_payoff for r in records) / len(records), 4),
            "min_cushion": round(min(r.real_cushion for r in records), 4),
            "max_scissors": round(max(r.face_reality_scissors for r in records), 4),
            "max_counterstrike": round(max(r.action.external_counterstrike for r in records), 4),
            "max_openness": round(max(r.action.tactical_openness for r in records), 4),
            "max_pain": round(max(r.env_before.counterpart_pain for r in records), 4),
        }
    return outputs


def render_2027_chart(outputs: Dict[str, Dict[str, Any]], out_png: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    colors = {
        "A_baseline_truce": "#64748B",
        "B_extreme_tech_tariff": "#DC2626",
        "C_internal_deflation_squeeze": "#D97706",
        "D_external_boom_domestic_relief": "#059669",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")
    fig.suptitle(
        "中国（ISTJ 47年校准底座）2026–2029 四大宏观与地缘剧本闭环推演对比（2027Q1 触发冲击）",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )

    sample_recs: List[LoopStepRecord] = next(iter(outputs.values()))["records"]
    labels = [r.label for r in sample_recs]
    x = list(range(len(labels)))

    panels = [
        (axes[0, 0], "1. 经济压力指数 ESI 演化", lambda r: r.economic_stress_index, 0.45, "参照线 0.45 (紧平衡)"),
        (axes[0, 1], "2. 真实部门缓冲垫 (Real Cushion)", lambda r: r.real_cushion, 0.34, "危机倒逼松绑阈值 0.34"),
        (axes[1, 0], "3. 对外非对称反制强度", lambda r: r.action.external_counterstrike, None, None),
        (axes[1, 1], "4. 务实开放松绑与休战意愿", lambda r: r.action.tactical_openness, None, None),
    ]

    for ax, title, getter, ref_val, ref_label in panels:
        ax.set_facecolor("#FFFFFF")
        for key, item in outputs.items():
            ys = [getter(r) for r in item["records"]]
            ax.plot(x, ys, "-o", markersize=4, linewidth=2.1, color=colors[key], label=item["title"])
        if ref_val is not None:
            ax.axhline(ref_val, color="#7C3AED", linestyle="--", linewidth=1.2, label=ref_label)
        ax.axvline(4, color="#94A3B8", linestyle=":", linewidth=1.2)
        ax.set_xticks(x[::2])
        ax.set_xticklabels(labels[::2], rotation=28, ha="right", fontsize=8.5)
        ax.set_ylim(0.10, 0.98)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=7.8, framealpha=0.9)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


if __name__ == "__main__":
    out_dir = Path("/Users/9thpreather/.gemini/antigravity/brain/5582bab0-c90b-4c39-ba7d-4415873d1649")
    chart_path = out_dir / "china_2027_outlook.png"
    res = run_all_2027_scenarios()
    render_2027_chart(res, chart_path)
    print(f"Chart saved to: {chart_path}")
    for key, item in res.items():
        ft = item["final_traits"]
        print(
            f"[{key}] {item['title']}\n"
            f"  平均ESI={item['avg_esi']:.3f} | 最低缓冲垫={item['min_cushion']:.3f} | 最大信号背离={item['max_scissors']:.3f} | "
            f"峰值反制={item['max_counterstrike']:.3f} | 峰值开放={item['max_openness']:.3f} | 对手峰值痛感={item['max_pain']:.3f}\n"
            f"  平均安全={item['avg_sec']:.3f} | 平均经济={item['avg_eco']:.3f} | 平均净收益={item['avg_net']:.3f} | "
            f"期末基线(O={ft.openness:.3f}, C={ft.conscientiousness:.3f}, N={ft.neuroticism:.3f})"
        )
        print("  关键季度轨迹:")
        for r in item["records"]:
            if r.label in ("2026Q1", "2026Q4", "2027Q1", "2027Q2", "2027Q3", "2027Q4", "2028Q2", "2029Q4"):
                print(
                    f"    {r.label} | 外压={r.env_before.external_pressure:.2f} 痛感={r.env_before.counterpart_pain:.2f} "
                    f"ESI={r.economic_stress_index:.2f} 缓冲={r.real_cushion:.2f} 表N={r.effective_ocean['N_eff']:.2f} "
                    f"表O={r.effective_ocean['O_eff']:.2f} | 管={r.action.domestic_control:.2f} 动={r.action.industrial_mobilization:.2f} "
                    f"反={r.action.external_counterstrike:.2f} 开={r.action.tactical_openness:.2f} | {r.attribution_layer}"
                )
