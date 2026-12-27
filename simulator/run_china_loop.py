"""Run 3 contrasting 5-year (20-quarter) closed-loop scenarios for China (CHN)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from simulator.closed_loop import (  # noqa: E402
    DynamicEnvironment,
    LoopStepRecord,
    QuarterShock,
    run_china_closed_loop,
)
from simulator.engine import load_nation_card  # noqa: E402
from simulator.models import TraitParameters  # noqa: E402


def configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def build_scenarios() -> List[Tuple[str, str, DynamicEnvironment, List[QuarterShock]]]:
    """Define 3 test scenarios for 2026Q1-2030Q4 (20 quarters)."""
    base_env = DynamicEnvironment(
        quarter_idx=0,
        label="2026Q1",
        external_pressure=0.52,
        external_demand=0.56,
        proxy_stress=0.54,
        counterpart_pain=0.35,
        months_to_cycle_node=18.0,
        trauma_active=False,
    )

    # Scenario 1: Baseline steady cycle
    s1_shocks: List[QuarterShock] = []

    # Scenario 2: Sudden Tech/Tariff Escalation in 2026Q3 hitting trauma red line
    s2_shocks = [
        QuarterShock(
            quarter_idx=2,  # 2026Q3
            delta_external_pressure=0.40,
            delta_external_demand=-0.18,
            delta_proxy_stress=0.08,
            trauma_active=True,
            note="2026Q3 突发全面高端算力与关税升级（触及卡脖子红线）",
        ),
    ]

    # Scenario 3: Domestic Debt/Youth Employment Stress Crunch in 2026Q3
    s3_shocks = [
        QuarterShock(
            quarter_idx=2,  # 2026Q3
            delta_external_pressure=0.05,
            delta_external_demand=-0.10,
            delta_proxy_stress=0.45,
            trauma_active=False,
            note="2026Q3 地方财政现金流与青年就业代理压力骤升（逼近内隐兜底警报）",
        ),
    ]

    return [
        ("基准情景", "#2563EB", base_env.copy(), s1_shocks),
        ("极限卡脖子情景", "#DC2626", base_env.copy(), s2_shocks),
        ("内部压力爆表情景", "#D97706", base_env.copy(), s3_shocks),
    ]


def render_closed_loop_dashboard(
    results: Dict[str, Tuple[str, List[LoopStepRecord], TraitParameters]],
    out_png: Path,
) -> None:
    configure_chinese_font()

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=160)
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle(
        "中国（ISTJ 严父）单国交互闭环推演：行动 → 环境反馈 → 双轨信用与性格慢演化（2026–2030）",
        fontsize=14.5,
        fontweight="bold",
        color="#111827",
        y=0.97,
    )

    sample_records = next(iter(results.values()))[1]
    labels = [r.label for r in sample_records]
    x = list(range(len(labels)))

    # Panel 1: External Pressure & Counterpart Pain Feedback (showing physical truce loop!)
    ax1 = axes[0, 0]
    ax1.set_facecolor("#FFFFFF")
    for name, (color, recs, _) in results.items():
        ax1.plot(x, [r.env_before.external_pressure for r in recs], "-o", color=color, linewidth=2.0, markersize=4.5, label=f"{name}：外部围堵压力")
    # Also show counterpart pain for Tech Escalation scenario
    esc_recs = results["极限卡脖子情景"][1]
    ax1.plot(x, [r.env_before.counterpart_pain for r in esc_recs], "--^", color="#7C3AED", linewidth=1.8, markersize=4.5, label="极限情景：对手物理痛感 (稀土/供应链)")
    ax1.axhline(0.62, color="#7C3AED", linestyle=":", linewidth=1.1, label="对手休战痛感阈值 (0.62)")
    ax1.set_ylim(0.05, 1.05)
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels(labels[::2], rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("压力 / 痛感强度 (0–1)")
    ax1.set_title("1. 外部压力与“物理反制逼出休战”闭环反馈", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.6, framealpha=0.92)
    ax1.grid(alpha=0.25)

    # Panel 2: Action Shifts under Scenario 2 (Escalation) vs Scenario 3 (Domestic Crunch)
    ax2 = axes[0, 1]
    ax2.set_facecolor("#FFFFFF")
    dom_recs = results["内部压力爆表情景"][1]
    ax2.plot(x, [r.action.external_counterstrike for r in esc_recs], "-o", color="#DC2626", linewidth=2.1, markersize=4.5, label="卡脖子情景：对外反制 (矿产/对等)")
    ax2.plot(x, [r.action.industrial_mobilization for r in esc_recs], "--s", color="#991B1B", linewidth=1.8, markersize=4.0, label="卡脖子情景：产业备胎动员")
    ax2.plot(x, [r.action.tactical_openness for r in dom_recs], "-d", color="#059669", linewidth=2.2, markersize=4.5, label="内压情景：务实松绑与稳经济开放")
    ax2.plot(x, [r.action.domestic_control for r in dom_recs], "--^", color="#D97706", linewidth=1.8, markersize=4.0, label="内压情景：对内强管控（触发疲劳刹车）")
    ax2.set_ylim(0.05, 1.02)
    ax2.set_xticks(x[::2])
    ax2.set_xticklabels(labels[::2], rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("动作输出强度 (0–1)")
    ax2.set_title("2. 不同环境压力触发的 4D 动作分化", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.92)
    ax2.grid(alpha=0.25)

    # Panel 3: Dual-Track Credibility Trajectory (Cr_int vs Cr_ext)
    ax3 = axes[1, 0]
    ax3.set_facecolor("#FFFFFF")
    for name, (color, recs, _) in results.items():
        ax3.plot(x, [r.traits_snapshot["Cr_int"] for r in recs], "-", color=color, linewidth=2.2, label=f"{name}：内隐信用 Cr_int")
        ax3.plot(x, [r.traits_snapshot["Cr_ext"] for r in recs], "--", color=color, linewidth=1.6, alpha=0.85, label=f"{name}：外显信用 Cr_ext")
    ax3.set_ylim(45, 98)
    ax3.set_xticks(x[::2])
    ax3.set_xticklabels(labels[::2], rotation=28, ha="right", fontsize=8.5)
    ax3.set_ylabel("信用积分 (0–100)")
    ax3.set_title("3. 内外双轨信用动态演化（行动后果直接改写信用账本）", fontsize=11.5, fontweight="bold")
    ax3.legend(loc="lower left", fontsize=7.2, ncol=2, framealpha=0.92)
    ax3.grid(alpha=0.25)

    # Panel 4: Slow Trait Plasticity & Net Payoff Trajectory
    ax4 = axes[1, 1]
    ax4.set_facecolor("#FFFFFF")
    for name, (color, recs, _) in results.items():
        ax4.plot(x, [r.actual_net_payoff for r in recs], "-o", color=color, linewidth=2.0, markersize=4.0, label=f"{name}：综合净收益 (安全+经济)")
    ax4_twin = ax4.twinx()
    ax4_twin.plot(x, [r.traits_snapshot["N"] for r in esc_recs], ":^", color="#7F1D1D", linewidth=1.8, markersize=4.0, label="卡脖子情景：危机敏感度 N 慢漂移 (右轴)")
    ax4_twin.plot(x, [r.traits_snapshot["O"] for r in dom_recs], ":d", color="#047857", linewidth=1.8, markersize=4.0, label="内压情景：开放性 O 慢漂移 (右轴)")
    ax4.set_ylim(0.28, 0.85)
    ax4_twin.set_ylim(0.25, 0.88)
    ax4.set_xticks(x[::2])
    ax4.set_xticklabels(labels[::2], rotation=28, ha="right", fontsize=8.5)
    ax4.set_ylabel("综合净收益 (0–1)")
    ax4_twin.set_ylabel("性格基线慢速漂移 (O / N)")
    ax4.set_title("4. 结果反馈与性格基线慢速可塑性（强惯性微调）", fontsize=11.5, fontweight="bold")

    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2, ncol=2, framealpha=0.94)
    ax4.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def write_closed_loop_report(
    initial_traits: TraitParameters,
    results: Dict[str, Tuple[str, List[LoopStepRecord], TraitParameters]],
    out_md: Path,
) -> None:
    lines = [
        "# 中国（CHN / ISTJ）单国交互闭环推演报告（2026–2030）",
        "",
        "## 一、三情景 20 季度闭环终点对比",
        f"- **初始国家性格卡**：`{initial_traits.mbti_type}` | O={initial_traits.openness:.3f}, C={initial_traits.conscientiousness:.3f}, N={initial_traits.neuroticism:.3f} | Cr_ext={initial_traits.explicit_credibility:.1f}, Cr_int={initial_traits.implicit_credibility:.1f}",
        "",
        "| 推演情景 | 期末 O | 期末 C | 期末 N | 期末 Cr_ext | 期末 Cr_int | 平均安全收益 | 平均经济健康 | 平均综合净收益 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for name, (_, recs, final_t) in results.items():
        avg_sec = sum(r.security_payoff for r in recs) / len(recs)
        avg_eco = sum(r.economic_health for r in recs) / len(recs)
        avg_net = sum(r.actual_net_payoff for r in recs) / len(recs)
        lines.append(
            f"| **{name}** | {final_t.openness:.3f} | {final_t.conscientiousness:.3f} | {final_t.neuroticism:.3f} | "
            f"{final_t.explicit_credibility:.1f} | {final_t.implicit_credibility:.1f} | {avg_sec:.3f} | {avg_eco:.3f} | {avg_net:.3f} |"
        )

    for name, (_, recs, _) in results.items():
        lines.extend(["", f"## 二、情景明细：{name}", ""])
        lines.append("| 季度 | 外部压力 | 内部压力 | 对手痛感 | 对内管控 | 产业动员 | 对外反制 | 战术开放 | 闭环归因与反馈逻辑 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for r in recs:
            # Show key quarters (first 2, shock/truce quarters, cycle peak, and every 2nd quarter) cleanly
            if r.quarter_idx < 4 or r.attribution_layer != "稳态闭环运行" or r.quarter_idx % 3 == 0 or r.quarter_idx == len(recs) - 1:
                lines.append(
                    f"| {r.label} | {r.env_before.external_pressure:.2f} | {r.env_before.proxy_stress:.2f} | "
                    f"{r.env_before.counterpart_pain:.2f} | {r.action.domestic_control:.2f} | "
                    f"{r.action.industrial_mobilization:.2f} | {r.action.external_counterstrike:.2f} | "
                    f"{r.action.tactical_openness:.2f} | **{r.attribution_layer}**：{r.attribution_reason} |"
                )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    initial_traits = load_nation_card("CHN")
    scenarios = build_scenarios()
    results: Dict[str, Tuple[str, List[LoopStepRecord], TraitParameters]] = {}

    for name, color, env0, shocks in scenarios:
        recs, final_t = run_china_closed_loop(initial_traits, env0, num_quarters=20, shocks=shocks)
        results[name] = (color, recs, final_t)
        avg_net = sum(r.actual_net_payoff for r in recs) / len(recs)
        print(
            f"[{name}] 期末 O={final_t.openness:.3f}, C={final_t.conscientiousness:.3f}, "
            f"N={final_t.neuroticism:.3f} | Cr_ext={final_t.explicit_credibility:.1f}, "
            f"Cr_int={final_t.implicit_credibility:.1f} | avg_net={avg_net:.3f}"
        )

    out_dir = Path(__file__).resolve().parent / "output"
    out_png = out_dir / "china_closed_loop.png"
    out_md = out_dir / "china_closed_loop_report.md"
    render_closed_loop_dashboard(results, out_png)
    write_closed_loop_report(initial_traits, results, out_md)
    print(f"Saved chart:  {out_png}")
    print(f"Saved report: {out_md}")


if __name__ == "__main__":
    main()
