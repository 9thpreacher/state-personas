"""China (CHN) Pilot Backtest, Recursive Attribution, and Visualization Runner."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402

from simulator.china_history import get_china_episodes  # noqa: E402
from simulator.engine import load_nation_card, run_recursive_backtest  # noqa: E402
from simulator.models import AttributionLog, TraitParameters  # noqa: E402


def configure_chinese_font() -> None:
    """Configure macOS/cross-platform Simplified Chinese font for Matplotlib."""
    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def render_dashboard(
    logs: List[AttributionLog],
    initial_traits: TraitParameters,
    final_traits: TraitParameters,
    out_png: Path,
) -> None:
    """Render a 4-panel visual audit of predictions, Brier score, trait stability, and revision reasons."""
    configure_chinese_font()

    years = [log.year_label for log in logs]
    x = list(range(len(logs)))
    p_init = [log.initial_prob for log in logs]
    p_post = [log.post_revision_prob for log in logs]
    actuals = [log.actual_outcome for log in logs]

    cum_brier_init = []
    cum_brier_post = []
    s_i, s_p = 0.0, 0.0
    for idx, log in enumerate(logs, start=1):
        s_i += log.initial_brier
        s_p += log.post_brier
        cum_brier_init.append(s_i / idx)
        cum_brier_post.append(s_p / idx)

    o_hist = [initial_traits.openness] + [log.snapshot_after["O"] for log in logs]
    c_hist = [initial_traits.conscientiousness] + [log.snapshot_after["C"] for log in logs]
    n_hist = [initial_traits.neuroticism] + [log.snapshot_after["N"] for log in logs]
    beta_hist = [initial_traits.beta_stress] + [log.snapshot_after["beta_stress"] for log in logs]
    x_trait = list(range(len(o_hist)))

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=160)
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle(
        "中国（ISTJ 控制回避型严父）历史回测与洋葱剥皮法递归学习轨迹（1998–2025）",
        fontsize=15,
        fontweight="bold",
        color="#1A202C",
        y=0.97,
    )

    # Panel 1: Predicted Probability vs Actual Outcome
    ax1 = axes[0, 0]
    ax1.set_facecolor("#FFFFFF")
    ax1.scatter(x, actuals, color="#111827", s=95, zorder=5, label="实际决策结果（1=强硬管控 / 0=开放休战）")
    ax1.plot(x, p_init, "--o", color="#DC2626", linewidth=1.8, markersize=6, label="事前初始预测概率")
    ax1.plot(x, p_post, "-s", color="#2563EB", linewidth=2.3, markersize=6, label="洋葱归因校准后概率")

    for i, log in enumerate(logs):
        if log.triggered_attribution:
            short_layer = (
                "第一层：漏报外因"
                if "第一层" in log.onion_layer
                else ("第二+三层微调" if "第三层" in log.onion_layer and "第二层" in log.onion_layer else ("第三层微调" if "第三层" in log.onion_layer else "第二层：代理/潮汐"))
            )
            offset_y = 0.14 if p_init[i] < 0.65 else -0.18
            if log.year_label == "2021":
                offset_y = -0.19
            elif log.year_label == "2022":
                offset_y = 0.17
            ax1.annotate(
                short_layer,
                xy=(i, p_init[i]),
                xytext=(i, min(0.94, max(0.10, p_init[i] + offset_y))),
                fontsize=7.6,
                color="#991B1B",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=0.9),
            )

    ax1.axhline(0.5, color="#9CA3AF", linestyle=":", linewidth=1)
    ax1.set_ylim(-0.08, 1.12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(years, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("强硬/管控响应概率", fontsize=10)
    ax1.set_title("1. 事前预测 vs. 归因修正后概率与真实决策对比", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower left", fontsize=8, framealpha=0.92)
    ax1.grid(alpha=0.25)

    # Panel 2: Cumulative Brier Score (Lower is Better)
    ax2 = axes[0, 1]
    ax2.set_facecolor("#FFFFFF")
    ax2.plot(x, cum_brier_init, "--o", color="#DC2626", linewidth=2.0, label="未归因前累积 Brier Score")
    ax2.plot(x, cum_brier_post, "-s", color="#059669", linewidth=2.4, label="递归学习校准后累积 Brier Score")
    ax2.axhline(0.25, color="#6B7280", linestyle=":", linewidth=1.2, label="随机瞎猜基准线 (0.25)")
    ax2.fill_between(x, cum_brier_post, cum_brier_init, color="#10B981", alpha=0.12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(years, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("累积 Brier Score（越低越准）", fontsize=10)
    ax2.set_title(
        f"2. 递归误差收敛（Brier: {cum_brier_init[-1]:.3f} → {cum_brier_post[-1]:.3f}）",
        fontsize=11.5,
        fontweight="bold",
    )
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax2.grid(alpha=0.25)

    # Panel 3: Parameter Trajectory (High Inertia Trait vs Adaptive Stress Coupling)
    ax3 = axes[1, 0]
    ax3.set_facecolor("#FFFFFF")
    x_labels = ["初始先验"] + years
    ax3.plot(x_trait, c_hist, "-o", color="#1D4ED8", linewidth=2.2, label="尽责性 C（性格基线）")
    ax3.plot(x_trait, n_hist, "-^", color="#B91C1C", linewidth=2.2, label="危机敏感度 N（性格基线）")
    ax3.plot(x_trait, o_hist, "-d", color="#D97706", linewidth=2.2, label="开放性 O（性格基线）")
    ax3.plot(x_trait, beta_hist, "--s", color="#7C3AED", linewidth=2.0, label="内部压力敏度 beta_stress（第二层状态耦合）")
    ax3.set_ylim(0.25, 1.02)
    ax3.set_xticks(x_trait)
    ax3.set_xticklabels(x_labels, rotation=28, ha="right", fontsize=8)
    ax3.set_ylabel("参数值 (0–1)", fontsize=10)
    ax3.set_title("3. 性格基线强惯性（≤10% 微调）vs. 压力耦合自适应轨迹", fontsize=11.5, fontweight="bold")
    ax3.legend(loc="lower right", fontsize=8, framealpha=0.92)
    ax3.grid(alpha=0.25)

    # Panel 4: Attribution Layer & Revision Reasons Summary
    ax4 = axes[1, 1]
    ax4.set_facecolor("#FFFFFF")
    layer_colors = []
    bars = []
    for log in logs:
        bars.append(abs(log.initial_prob - log.actual_outcome))
        if not log.triggered_attribution:
            layer_colors.append("#9CA3AF")
        elif "第一层" in log.onion_layer:
            layer_colors.append("#F59E0B")
        elif "第二层 + 第三层" in log.onion_layer:
            layer_colors.append("#EF4444")
        elif "第二层" in log.onion_layer:
            layer_colors.append("#3B82F6")
        else:
            layer_colors.append("#8B5CF6")

    ax4.bar(x, bars, color=layer_colors, alpha=0.88, width=0.58)
    ax4.axhline(0.25, color="#DC2626", linestyle="--", linewidth=1.2, label="误差警报触发线 (0.25)")

    for i, log in enumerate(logs):
        if log.triggered_attribution:
            short_tag = (
                "漏报外因"
                if "第一层" in log.onion_layer
                else ("代理+微调" if "第三层" in log.onion_layer else "隐藏代理指标")
            )
            ax4.text(i, bars[i] + 0.025, short_tag, ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1F2937")

    ax4.set_ylim(0, 1.05)
    ax4.set_xticks(x)
    ax4.set_xticklabels(years, rotation=28, ha="right", fontsize=8.5)
    ax4.set_ylabel("事前预测绝对误差 |p - o|", fontsize=10)
    ax4.set_title("4. 误差归因层级定位（为什么没猜准 & 改了哪一层）", fontsize=11.5, fontweight="bold")

    legend_patches = [
        mpatches.Patch(color="#9CA3AF", label="命中（无须修正）"),
        mpatches.Patch(color="#F59E0B", label="第一层：外部黑天鹅（不改性格）"),
        mpatches.Patch(color="#3B82F6", label="第二层：代理指标/潮汐校准"),
        mpatches.Patch(color="#EF4444", label="第二+三层：代理校准+≤10%微调"),
    ]
    ax4.legend(handles=legend_patches, loc="upper left", fontsize=7.8, framealpha=0.92)
    ax4.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def write_markdown_report(
    logs: List[AttributionLog],
    initial_traits: TraitParameters,
    final_traits: TraitParameters,
    out_md: Path,
) -> None:
    """Export full step-by-step Chinese audit trail and attribution explanations."""
    avg_init_bs = sum(l.initial_brier for l in logs) / len(logs)
    avg_post_bs = sum(l.post_brier for l in logs) / len(logs)

    lines = [
        "# 中国（CHN / ISTJ）历史回测与递归归因审阅报告",
        "",
        "## 一、全局校验指标汇总",
        f"- **初始国家性格卡**：`{initial_traits.mbti_type}` | O={initial_traits.openness:.2f}, C={initial_traits.conscientiousness:.2f}, A={initial_traits.agreeableness:.2f}, N={initial_traits.neuroticism:.2f} | Cr_ext={initial_traits.explicit_credibility:.0f}, Cr_int={initial_traits.implicit_credibility:.0f} | alpha={initial_traits.alpha:.2f}, beta={initial_traits.beta_stress:.2f}, gamma={initial_traits.gamma_external:.2f}",
        f"- **递归学习后参数**：O={final_traits.openness:.3f}, C={final_traits.conscientiousness:.3f}, A={final_traits.agreeableness:.3f}, N={final_traits.neuroticism:.3f} | Cr_ext={final_traits.explicit_credibility:.1f}, Cr_int={final_traits.implicit_credibility:.1f} | alpha={final_traits.alpha:.3f}, beta={final_traits.beta_stress:.3f}, gamma={final_traits.gamma_external:.3f}",
        f"- **平均 Brier Score 收敛**：事前静态基线 **`{avg_init_bs:.4f}`** → 洋葱剥皮递归校准后 **`{avg_post_bs:.4f}`**（越接近 0 越精准；0.25 为随机瞎猜线）。",
        "",
        "## 二、逐年预测、误差归因与修正理由全链路记录",
        "",
        "| 年份 | 历史决策节点 | 事前预测 | 实际结果 | 校准后预测 | 归因触发层级 | 参数变动 |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
    ]

    for log in logs:
        delta_str = ", ".join(f"{k}:{v:+.3f}" for k, v in log.param_deltas.items()) if log.param_deltas else "无"
        outcome_txt = "1 (强硬/管控)" if log.actual_outcome == 1 else "0 (开放/休战)"
        lines.append(
            f"| {log.year_label} | {log.title} | {log.initial_prob:.1%} | {outcome_txt} | {log.post_revision_prob:.1%} | {log.onion_layer} | `{delta_str}` |"
        )

    lines.extend(["", "## 三、单步复盘详单（为什么没猜准 → 修正理由）", ""])
    for log in logs:
        lines.append(f"### {log.year_label}：{log.title} (`{log.episode_id}`)")
        lines.append(f"- **政体潮汐乘数**：$M_{{cycle}} = {log.m_cycle:.3f}$ | **事前 Brier**：`{log.initial_brier:.4f}` → **校准后 Brier**：`{log.post_brier:.4f}`")
        lines.append(f"- **洋葱剥皮定位**：**{log.onion_layer}**")
        lines.append(f"- **修正理由与机制复盘**：{log.revision_reason}")
        if log.param_deltas:
            lines.append(f"- **本轮参数修正明细**：`{log.param_deltas}`")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    initial_traits = load_nation_card("CHN")
    episodes = get_china_episodes()
    logs, final_traits = run_recursive_backtest(initial_traits, episodes, error_threshold=0.25)

    out_dir = Path(__file__).resolve().parent / "output"
    out_png = out_dir / "china_recursive_learning.png"
    out_md = out_dir / "china_backtest_report.md"

    render_dashboard(logs, initial_traits, final_traits, out_png)
    write_markdown_report(logs, initial_traits, final_traits, out_md)

    avg_init_bs = sum(l.initial_brier for l in logs) / len(logs)
    avg_post_bs = sum(l.post_brier for l in logs) / len(logs)
    print(f"China Pilot Backtest Complete | Episodes: {len(logs)}")
    print(f"Brier Score: initial={avg_init_bs:.4f} -> calibrated={avg_post_bs:.4f}")
    for log in logs:
        flag = "*" if log.triggered_attribution else " "
        print(
            f"[{flag}] {log.year_label:10s} | p_init={log.initial_prob:.1%} | actual={log.actual_outcome} | "
            f"p_post={log.post_revision_prob:.1%} | {log.onion_layer}"
        )
    print(f"Saved chart:  {out_png}")
    print(f"Saved report: {out_md}")


if __name__ == "__main__":
    main()
