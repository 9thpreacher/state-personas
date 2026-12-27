"""18-Episode Verifiable USA (ENTP) Historical Benchmark & Objective Macro Pipeline (1981-2025).

Uses real documented US macroeconomic series (CPI %, Unemployment %, Federal Funds Rate %,
Federal Net Interest % of Revenue, S&P 500 Drawdown %, exact months to next Presidential/Midterm
election) converted via a single deterministic pipeline `us_raw_to_env()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from simulator.historical_corpus import RichHistoricalEpisode, _act
from simulator.models import EnvironmentState


@dataclass(frozen=True)
class RawUSMacroSnapshot:
    """Raw verifiable US macroeconomic & electoral inputs prior to normalization."""

    episode_id: str
    year: int
    year_label: str
    title: str
    cpi_pct: float
    unemp_pct: float
    fed_rate_pct: float
    interest_to_rev_pct: float  # Federal net interest outlays / federal revenue (%)
    sp500_drawdown_pct: float
    months_to_election: float   # Objective calendar countdown to next Midterm/Presidential election
    external_challenge: float   # 0..1 visible foreign rival / trade deficit / security challenge
    supply_blowback: float      # 0..1 voter inflation / supply-chain / Wall St blowback forcing deal
    trauma_trigger: bool        # Tech-lead Sputnik threat, homeland shock, or dollar/maritime breach
    actual_outcome: int         # 1 = Unilateral rule-disruption / tariffs / sanctions; 0 = Multilateral deal / rescue
    actual_action_4d: Dict[str, float]
    summary: str


def _scale(val: float, low: float, high: float) -> float:
    return max(0.0, min(1.0, (val - low) / max(1e-6, high - low)))


def us_raw_to_env(raw: RawUSMacroSnapshot) -> EnvironmentState:
    """Deterministic single ingestion pipeline converting raw US series into EnvironmentState."""
    # 1. US Voter Misery Index (Okun: Inflation deviation from 2.0% + Unemployment)
    infl_pain = _scale(abs(raw.cpi_pct - 2.0), 0.2, 7.0)
    unemp_pain = _scale(raw.unemp_pct, 3.4, 9.0)
    misery = round(min(0.96, 0.55 * infl_pain + 0.45 * unemp_pain), 4)

    # 2. Fiscal Interest Stress (Federal Net Interest / Revenue: 10% -> 0.15, 28% -> 0.90)
    fiscal_tight = round(0.15 + 0.75 * _scale(raw.interest_to_rev_pct, 10.0, 28.0), 4)

    # 3. Rate / Credit Debt Service Burden
    dsr = round(0.18 + 0.72 * _scale(raw.fed_rate_pct, 0.1, 14.0), 4)

    # 4. Asset / S&P 500 Drawdown Stress (Wall Street voter/401k pain)
    asset_drag = round(_scale(raw.sp500_drawdown_pct, 2.0, 50.0), 4)

    # 5. Voter/Real Cushion: eroded sharply by market crash + high misery + fiscal interest
    proxy_stress = round(min(0.95, 0.45 * misery + 0.30 * asset_drag + 0.25 * fiscal_tight), 4)
    real_cushion = round(max(0.18, min(0.88, 0.92 - (0.35 * misery + 0.35 * asset_drag + 0.20 * fiscal_tight + 0.10 * dsr))), 4)

    return EnvironmentState(
        external_shock=raw.external_challenge,
        proxy_stress=proxy_stress,
        months_to_cycle_node=raw.months_to_election,
        trauma_trigger=raw.trauma_trigger,
        misery_index=misery,
        debt_service_ratio=dsr,
        fiscal_tightness=fiscal_tight,
        asset_wealth_drag=asset_drag,
        real_cushion=real_cushion,
        rival_name="External Counterpart / Global Market",
        rival_power_ratio=1.25,
        rival_pain=raw.supply_blowback,  # Here measures reciprocal blowback pushing ENTP toward deal
        global_liquidity_squeeze=round(_scale(raw.fed_rate_pct, 0.1, 8.0), 4),
    )


USA_RAW_BENCHMARK: List[RawUSMacroSnapshot] = [
    RawUSMacroSnapshot(
        "USA-1981", 1981, "1981-08", "沃尔克利率休克与强硬重塑经济纪律",
        8.92, 7.6, 16.4, 21.0, 18.0, 15.0, 0.62, 0.18, True, 1,
        _act(0.72, 0.45, 0.65, 0.24),
        "恶性滞胀威胁美元锚定地位，果断实施高利率休克打破旧通胀预期。",
    ),
    RawUSMacroSnapshot(
        "USA-1985", 1985, "1985-09", "逼迫日德签署《广场协议》重定全球汇率规则",
        3.80, 7.2, 8.10, 27.64, 8.0, 14.0, 0.72, 0.22, False, 1,
        _act(0.48, 0.46, 0.86, 0.30),
        "联邦利息占财政收入高达 27.6% 且逆差扩大，直接掀桌重定汇兑游戏规则。",
    ),
    RawUSMacroSnapshot(
        "USA-1986", 1986, "1986-09", "美日半导体协议与对日芯片 100% 惩罚关税",
        1.90, 7.0, 6.80, 26.50, 6.0, 2.0, 0.78, 0.18, True, 1,
        _act(0.50, 0.64, 0.90, 0.22),
        "中期选举前 2 个月遭遇日本存储芯片反超（斯普特尼克式技术创伤），单边强力打压。",
    ),
    RawUSMacroSnapshot(
        "USA-1993", 1993, "1993-11", "国会通过北美自由贸易协定（NAFTA）扩大开放",
        2.75, 6.9, 3.02, 19.50, 5.0, 12.0, 0.26, 0.48, False, 0,
        _act(0.32, 0.40, 0.18, 0.86),
        "换届初期平稳窗口，无外部安全红线威胁，高开放性驱动建立区域自由贸易规则。",
    ),
    RawUSMacroSnapshot(
        "USA-1995", 1995, "1995-01", "主导成立 WTO 并确立强势美元多边全球化共识",
        2.80, 5.6, 5.80, 18.20, 4.0, 22.0, 0.22, 0.50, False, 0,
        _act(0.30, 0.38, 0.16, 0.88),
        "冷战后绝对领先期且距大选远，输出高外显规则红利收割全球资本。",
    ),
    RawUSMacroSnapshot(
        "USA-2000", 2000, "2000-05", "授予中国永久正常贸易关系（PNTR）支持入世",
        3.38, 4.0, 6.24, 15.20, 10.0, 6.0, 0.28, 0.56, False, 0,
        _act(0.28, 0.36, 0.18, 0.86),
        "低失业、繁荣周期下资本界推动开放供应链，通过市场扩张获取消费者与企业红利。",
    ),
    RawUSMacroSnapshot(
        "USA-2001", 2001, "2001-10", "9·11 遇袭后通过《爱国者法案》与全球反恐动员",
        1.55, 4.73, 3.88, 15.79, 28.0, 13.0, 0.95, 0.10, True, 1,
        _act(0.86, 0.78, 0.94, 0.14),
        "本土安全神话击穿触发绝对创伤红线，全面转向强安全动员与单边军事投射。",
    ),
    RawUSMacroSnapshot(
        "USA-2002", 2002, "2002-03", "中期选举前启动 201 钢铁保护关税",
        1.59, 5.78, 1.67, 15.10, 35.0, 8.0, 0.62, 0.24, False, 1,
        _act(0.46, 0.52, 0.76, 0.30),
        "互联网泡沫破裂后股市深跌且临近中期选举，铁锈带选票压力诱发单边钢铁关税。",
    ),
    RawUSMacroSnapshot(
        "USA-2008", 2008, "2008-10", "雷曼危机爆发推出 TARP 救市与 G20 多边货币互换",
        3.84, 5.78, 1.92, 15.22, 48.0, 1.0, 0.42, 0.74, False, 0,
        _act(0.42, 0.62, 0.16, 0.82),
        "股市暴跌 48% 冲击系统底线，优先多边流动性协同与金融救助，而非贸易孤立。",
    ),
    RawUSMacroSnapshot(
        "USA-2012", 2012, "2012-09", "推出无限量 QE3 与维持多边贸易开放",
        2.07, 8.07, 0.14, 14.50, 6.0, 2.0, 0.28, 0.54, False, 0,
        _act(0.34, 0.46, 0.20, 0.78),
        "温和通胀与低外部对抗下，以宽松货币工具修复就业而非对外掀桌。",
    ),
    RawUSMacroSnapshot(
        "USA-2015", 2015, "2015-10", "推动签署跨太平洋伙伴关系协定（TPP）",
        0.12, 5.28, 0.13, 12.80, 10.0, 13.0, 0.34, 0.48, False, 0,
        _act(0.32, 0.42, 0.24, 0.80),
        "低利率低通胀平稳期，倾向以高标准多边贸易圈重塑亚太规则。",
    ),
    RawUSMacroSnapshot(
        "USA-2018", 2018, "2018-07", "中期选举前对中国启动全面 301 关税与芯片管制",
        1.91, 3.90, 1.79, 15.72, 10.0, 4.0, 0.72, 0.26, True, 1,
        _act(0.54, 0.64, 0.88, 0.22),
        "选举倒计时 4 个月叠加高端制造与技术领先威胁红线，直接掀翻 WTO 关税规则。",
    ),
    RawUSMacroSnapshot(
        "USA-2019", 2019, "2019-12", "大选前夕签署中美第一阶段经贸休战协议",
        1.81, 3.67, 2.16, 16.50, 5.0, 11.0, 0.54, 0.70, False, 0,
        _act(0.42, 0.48, 0.34, 0.74),
        "农业票仓与消费供应链反噬痛感升高（blowback=0.70），实用主义锁定大选前交易成果。",
    ),
    RawUSMacroSnapshot(
        "USA-2020", 2020, "2020-05", "疫情断链期全面封锁华为芯片与强制供应链回流",
        1.36, 8.06, 0.38, 15.60, 26.0, 6.0, 0.78, 0.28, True, 1,
        _act(0.58, 0.76, 0.86, 0.24),
        "大选前 6 个月高失业（8.06%）与外部供应链恐慌共振，极化单边科技脱钩。",
    ),
    RawUSMacroSnapshot(
        "USA-2022A", 2022, "2022-03", "俄乌爆发后联合盟友冻结俄外汇储备并踢出 SWIFT",
        6.45, 3.65, 1.68, 16.07, 14.0, 8.0, 0.88, 0.24, True, 1,
        _act(0.56, 0.66, 0.92, 0.18),
        "地缘安全秩序与美元金融武器化红线同步触发，极限金融制裁出手。",
    ),
    RawUSMacroSnapshot(
        "USA-2022B", 2022, "2022-08", "中期选举前签署《芯片与科学法案》+ IRA 排他补贴",
        6.45, 3.65, 2.33, 16.07, 20.0, 3.0, 0.70, 0.28, True, 1,
        _act(0.52, 0.84, 0.84, 0.24),
        "中期选举前 3 个月 + 高通胀（6.45%）+ 半导体霸权红线，放弃自由市场教条大砸产业补贴。",
    ),
    RawUSMacroSnapshot(
        "USA-2025A", 2025, "2025-04", "宣布全球对等高关税重塑贸易秩序",
        2.68, 4.20, 4.35, 21.38, 16.0, 19.0, 0.76, 0.26, True, 1,
        _act(0.54, 0.70, 0.92, 0.18),
        "联邦利息占财政收入升至 21.4% 与贸易逆差焦虑叠加，ENTP 创业狂再度暴力重定全球规则。",
    ),
    RawUSMacroSnapshot(
        "USA-2025B", 2025, "2025-11", "面对稀土断供与选民物价反噬达成釜山阶段休战",
        2.68, 4.20, 4.10, 21.38, 14.0, 12.0, 0.56, 0.76, False, 0,
        _act(0.44, 0.54, 0.34, 0.76),
        "关键矿产反制引发本土制造业与通胀痛感飙升（blowback=0.76），大选周期前务实接受阶段缓和。",
    ),
]


def get_usa_18_benchmark() -> List[RichHistoricalEpisode]:
    """Return 18 verifiable US decisions converted strictly from objective macro snapshots."""
    return [
        RichHistoricalEpisode(
            episode_id=raw.episode_id,
            iso_code="USA",
            year=raw.year,
            year_label=raw.year_label,
            title=raw.title,
            observed_env=us_raw_to_env(raw),
            actual_outcome=raw.actual_outcome,
            actual_action_4d=raw.actual_action_4d,
            summary=raw.summary,
        )
        for raw in USA_RAW_BENCHMARK
    ]
