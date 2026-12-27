"""Expanded 28-Episode Multi-Nation Historical Corpus (1978-2025).

Includes actor-specific counterpart asymmetry (rival_power_ratio, rival_pain),
macroeconomic ESI priors, Global Financial Cycle liquidity squeeze, institutional
veto concentration, and realized 4D behavioral action targets across CHN, USA, JPN, DEU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from simulator.models import EnvironmentState


@dataclass
class RichHistoricalEpisode:
    """Historical benchmark episode with counterpart profile and 4D ground-truth actions."""

    episode_id: str
    iso_code: str
    year: int
    year_label: str
    title: str
    observed_env: EnvironmentState
    actual_outcome: int  # 1 = control/mobilization/counterstrike; 0 = opening/concession/truce
    actual_action_4d: Dict[str, float]
    summary: str


def _act(dc: float, im: float, ec: float, to: float) -> Dict[str, float]:
    return {
        "domestic_control": dc,
        "industrial_mobilization": im,
        "external_counterstrike": ec,
        "tactical_openness": to,
    }


def get_expanded_corpus() -> List[RichHistoricalEpisode]:
    """Return 28 chronologically sorted historical episodes (1978-2025) across CHN/USA/JPN/DEU."""
    episodes = [
        # --- CHINA (16 episodes, 1978-2025) ---
        RichHistoricalEpisode(
            "CHN-1978", "CHN", 1978, "1978", "十一届三中全会启动改革开放",
            EnvironmentState(0.28, 0.45, 24.0, False, "", 0.78, 0.15, 0.80, 0.65, 0.24,
                             "美日西方资本阵营", 0.35, 0.45, 0.30, 0.30, 0.85, 0.85),
            0, _act(0.45, 0.35, 0.15, 0.86),
            "国民经济濒临崩溃边缘（真实缓冲垫极低），危机倒逼打破意识形态束缚开放引资。",
        ),
        RichHistoricalEpisode(
            "CHN-1992", "CHN", 1992, "1992", "南方谈话重启市场化与招商引资",
            EnvironmentState(0.55, 0.58, 10.0, False, "", 0.66, 0.22, 0.74, 0.55, 0.30,
                             "西方制裁与东欧剧变外部冷战", 0.45, 0.52, 0.50, 0.35, 0.80, 0.85),
            0, _act(0.50, 0.45, 0.20, 0.84),
            "面对外部封锁与内部滞胀，借开放市场与下海潮重激活现金流，防止缓冲垫跌穿。",
        ),
        RichHistoricalEpisode(
            "CHN-1998", "CHN", 1998, "1998", "亚洲金融危机死守人民币汇率 8.28",
            EnvironmentState(0.78, 0.68, 18.0, False, "", 0.56, 0.18, 0.35, 0.40, 0.56,
                             "国际做空资本与东南亚货币危机", 1.15, 0.30, 0.25, 0.65, 0.60, 0.15),
            1, _act(0.78, 0.76, 0.45, 0.32),
            "依托当时低债务与尚存缓冲垫，强力稳汇率并开闸国债基建托底。",
        ),
        RichHistoricalEpisode(
            "CHN-2001", "CHN", 2001, "2001", "让渡关税与服务业壁垒加入 WTO",
            EnvironmentState(0.30, 0.40, 12.0, False, "", 0.72, 0.42, 0.76, 0.68, 0.29,
                             "美欧主导的多边贸易体系", 0.45, 0.50, 0.35, 0.42, 0.65, 0.85),
            0, _act(0.48, 0.46, 0.18, 0.88),
            "国企下岗与银行坏账使真实缓冲垫跌破底线，危机倒逼签下高标准开放入世协议。",
        ),
        RichHistoricalEpisode(
            "CHN-2008", "CHN", 2008, "2008", "全球金融海啸拍出四万亿基建动员",
            EnvironmentState(0.88, 0.72, 24.0, False, "", 0.64, 0.22, 0.20, 0.48, 0.72,
                             "全球外需断崖（次贷危机中心美国）", 0.85, 0.78, 0.85, 0.28, 0.45, 0.15),
            1, _act(0.68, 0.92, 0.30, 0.45),
            "手头财政极宽裕且 DSR 极低，遭遇外需休克后瞬间全功率激活基建工程动员。",
        ),
        RichHistoricalEpisode(
            "CHN-2012", "CHN", 2012, "2012", "黄岩岛与南海对菲海警/水果检疫反制",
            EnvironmentState(0.68, 0.42, 6.0, True, "主权红线", 0.36, 0.45, 0.36, 0.35, 0.66,
                             "菲律宾", 3.60, 0.20, 0.40, 0.25, 0.55, 0.15),
            1, _act(0.62, 0.54, 0.86, 0.25),
            "对实力高度不对称的小国触碰主权红线，迅速打出低成本强硬反制与实控锁定。",
        ),
        RichHistoricalEpisode(
            "CHN-2015A", "CHN", 2015, "2015 上半", "供给侧改革与影子银行金融去杠杆",
            EnvironmentState(0.35, 0.66, 22.0, False, "", 0.44, 0.68, 0.50, 0.58, 0.52,
                             "国内金融过剩周期", 1.00, 0.20, 0.20, 0.45, 0.65, 0.15),
            1, _act(0.84, 0.70, 0.22, 0.36),
            "全社会偿债负担 DSR 升至高位，高 C 严父体系出手强拆影子银行高杠杆。",
        ),
        RichHistoricalEpisode(
            "CHN-2015B", "CHN", 2015, "2015-16", "美联储加息与 811 汇改后收紧资本外流防线",
            EnvironmentState(0.54, 0.60, 18.0, False, "", 0.46, 0.66, 0.52, 0.62, 0.49,
                             "美联储加息周期与国际做空资金", 0.70, 0.22, 0.35, 0.84, 0.72, 0.15),
            1, _act(0.88, 0.55, 0.42, 0.28),
            "全球美元流动性骤紧引发资本外流抽血，强化跨境结售汇与资本项目强管控。",
        ),
        RichHistoricalEpisode(
            "CHN-2016", "CHN", 2016, "2016", "萨德入韩后非对称旅游与文娱供应链反制",
            EnvironmentState(0.72, 0.48, 12.0, True, "战略纵深红线", 0.40, 0.64, 0.48, 0.44, 0.56,
                             "韩国", 2.40, 0.35, 0.55, 0.48, 0.70, 0.15),
            1, _act(0.64, 0.58, 0.82, 0.30),
            "中等邻国安全越线且对华市场高度依赖（power_ratio=2.4），精准触发非对称市场反制。",
        ),
        RichHistoricalEpisode(
            "CHN-2018", "CHN", 2018, "2018", "美方芯片制裁与 301 关税触发全链备胎动员",
            EnvironmentState(0.82, 0.52, 18.0, True, "卡脖子断供", 0.42, 0.62, 0.44, 0.42, 0.58,
                             "美国", 0.82, 0.28, 0.72, 0.62, 0.68, 0.15),
            1, _act(0.76, 0.90, 0.78, 0.30),
            "美国单边技术卡脖子触发安全红线，关闭纯商业 ROI 计算转向举国自主替代。",
        ),
        RichHistoricalEpisode(
            "CHN-2019", "CHN", 2019, "2019 底", "中美签署第一阶段经贸采购与休战协议",
            EnvironmentState(0.68, 0.58, 30.0, False, "", 0.48, 0.64, 0.52, 0.50, 0.50,
                             "美国（2020大选前通胀与农业票仓痛感）", 0.85, 0.68, 0.88, 0.42, 0.62, 0.85),
            0, _act(0.55, 0.60, 0.34, 0.74),
            "对手在大选前夕感受到农业与消费通胀痛感（rival_pain=0.68），双方达成战术阶段协议。",
        ),
        RichHistoricalEpisode(
            "CHN-2021", "CHN", 2021, "2021", "平台反垄断叫停上市与房企三条红线整顿",
            EnvironmentState(0.32, 0.68, 14.0, False, "", 0.38, 0.74, 0.42, 0.55, 0.50,
                             "国内资本无序扩张与地产泡沫", 1.00, 0.25, 0.25, 0.28, 0.62, 0.15),
            1, _act(0.90, 0.62, 0.25, 0.24),
            "高 DSR 叠加政体周期前夜风控焦虑，严父对民企高杠杆和数据边界骤然收紧控盘。",
        ),
        RichHistoricalEpisode(
            "CHN-2022", "CHN", 2022, "2022 底", "结束三年刚性封控骤然转向全面放开拼经济",
            EnvironmentState(0.25, 0.76, 1.0, False, "", 0.72, 0.76, 0.80, 0.74, 0.27,
                             "内部现金流枯竭与全球供应链外移", 1.00, 0.52, 0.35, 0.82, 0.84, 0.85),
            0, _act(0.26, 0.42, 0.20, 0.86),
            "财政现金流枯竭且真实缓冲垫跌破底线（0.27），在节点过后迅速弃守旧管控放开救经济。",
        ),
        RichHistoricalEpisode(
            "CHN-2024", "CHN", 2024, "2024", "单边免签信号扩围 + 白名单与化债汲取并行",
            EnvironmentState(0.65, 0.74, 10.0, False, "", 0.60, 0.76, 0.68, 0.74, 0.44,
                             "美欧电动车关税与高利率周期", 0.90, 0.42, 0.80, 0.74, 0.45, 0.15),
            1, _act(0.76, 0.80, 0.58, 0.56),
            "补偿性地位信号推动单边免签外交示好，同时内部高 DSR 与高汲取托底产业升级。",
        ),
        RichHistoricalEpisode(
            "CHN-2025A", "CHN", 2025, "2025 上半", "三位数关税下重稀土/磁材反制与算力突围",
            EnvironmentState(0.92, 0.68, 16.0, True, "三位数关税与算力断供", 0.58, 0.74, 0.66, 0.68, 0.43,
                             "美国", 0.88, 0.36, 0.45, 0.58, 0.74, 0.15),
            1, _act(0.74, 0.88, 0.92, 0.30),
            "极限关税触及创伤与尊严红线，立刻启动重稀土非对称卡点反制与国产算力突围。",
        ),
        RichHistoricalEpisode(
            "CHN-2025B", "CHN", 2025, "2025 底", "釜山框架互降关税与稀土管制阶段性休战",
            EnvironmentState(0.58, 0.62, 10.0, False, "", 0.62, 0.75, 0.70, 0.68, 0.39,
                             "美国（供应链断链与通胀痛感飙升）", 0.92, 0.74, 0.65, 0.48, 0.80, 0.85),
            0, _act(0.52, 0.62, 0.32, 0.78),
            "对手遭受稀土与供应链物理痛感（rival_pain=0.74）主动释放谈判台阶，顺势战术休战。",
        ),

        # --- USA (6 episodes, 1985-2025) ---
        RichHistoricalEpisode(
            "USA-1985", "USA", 1985, "1985", "逼迫日德签署《广场协议》美元贬值",
            EnvironmentState(0.68, 0.62, 14.0, False, "", 0.54, 0.42, 0.58, 0.40, 0.54,
                             "日本与西德贸易顺差", 1.80, 0.32, 0.50, 0.55, 0.62, 0.15),
            1, _act(0.45, 0.48, 0.84, 0.32),
            "ENTP 创业狂面对贸易逆差不勒自己裤腰带，直接重定汇率规则强压顺差盟友买单。",
        ),
        RichHistoricalEpisode(
            "USA-2008", "USA", 2008, "2008", "雷曼破产后推出 TARP 金融救市与 QE",
            EnvironmentState(0.45, 0.88, 2.0, False, "", 0.78, 0.82, 0.68, 0.86, 0.28,
                             "华尔街系统性次贷崩盘", 1.00, 0.40, 0.30, 0.45, 0.50, 0.85),
            0, _act(0.42, 0.58, 0.18, 0.76),
            "大选零距离撞上资产负债表危机（真实缓冲垫崩至 0.28），果断货币放水与自由市场救助协同。",
        ),
        RichHistoricalEpisode(
            "USA-2018", "USA", 2018, "2018", "中期选举前对中国发起全面 301 关税战",
            EnvironmentState(0.66, 0.62, 4.0, True, "技术领先地位威胁", 0.42, 0.50, 0.55, 0.30, 0.62,
                             "中国制造业崛起", 1.25, 0.45, 0.45, 0.52, 0.58, 0.15),
            1, _act(0.56, 0.62, 0.88, 0.22),
            "极强政体潮汐振幅（alpha=0.72）叠加技术霸权创伤红线，瞬间掀翻多边 WTO 规则。",
        ),
        RichHistoricalEpisode(
            "USA-2020", "USA", 2020, "2020", "疫情冲击下直接发钱与供应链去中国化法案",
            EnvironmentState(0.75, 0.82, 6.0, False, "", 0.76, 0.60, 0.62, 0.45, 0.36,
                             "疫情断链与选民民生怒火", 1.15, 0.35, 0.60, 0.20, 0.65, 0.15),
            1, _act(0.58, 0.76, 0.72, 0.35),
            "低内部挤压耐受度使美国不能靠紧缩民生活下去，直接财政发钱安抚国内、对外甩锅脱钩。",
        ),
        RichHistoricalEpisode(
            "USA-2022", "USA", 2022, "2022", "《芯片法案》产业回流 + 联储暴力加息抽血全球",
            EnvironmentState(0.62, 0.68, 3.0, True, "高端芯片与通胀压力", 0.66, 0.56, 0.58, 0.50, 0.52,
                             "全球通胀与东亚芯片供应链", 1.20, 0.48, 0.50, 0.88, 0.68, 0.15),
            1, _act(0.52, 0.82, 0.84, 0.28),
            "中期选举前高通胀诱发美元暴力加息（GFC=0.88）+ 产业排他补贴重定半导体规则。",
        ),
        RichHistoricalEpisode(
            "USA-2025", "USA", 2025, "2025 底", "面对滞胀与供应链断供被迫释放贸易休战台阶",
            EnvironmentState(0.58, 0.70, 12.0, False, "", 0.68, 0.76, 0.78, 0.58, 0.32,
                             "中国稀土反制与选民生活成本危机", 1.05, 0.72, 0.55, 0.55, 0.82, 0.85),
            0, _act(0.45, 0.56, 0.38, 0.74),
            "财政利息高企且选民对物价与缺货痛感（rival_pain=0.72）反噬，被迫收缩全面战线换休战。",
        ),

        # --- JAPAN & GERMANY (6 episodes, 1985-2024) ---
        RichHistoricalEpisode(
            "JPN-1985", "JPN", 1985, "1985", "日本顺从美方压力签署《广场协议》让日元大幅升值",
            EnvironmentState(0.76, 0.35, 16.0, False, "", 0.24, 0.30, 0.25, 0.20, 0.76,
                             "美国（安全保护伞提供者）", 0.35, 0.65, 0.75, 0.40, 0.48, 0.85),
            0, _act(0.46, 0.42, 0.12, 0.85),
            "ISFJ 极高宜人性（0.80）遇强硬宗主国施压，吞下长期痛苦选择对外顺从妥协。",
        ),
        RichHistoricalEpisode(
            "JPN-1997", "JPN", 1997, "1997", "亚洲风暴与泡沫后错失宽松仍坚持财政加税收紧",
            EnvironmentState(0.58, 0.72, 18.0, False, "", 0.52, 0.82, 0.68, 0.84, 0.42,
                             "亚洲金融危机与美元流动性趋紧", 0.75, 0.30, 0.30, 0.76, 0.66, 0.15),
            1, _act(0.78, 0.45, 0.16, 0.30),
            "高 C 规则官僚惯性叠加全球流动性抽紧，选择对内吞咽通缩紧缩也不轻易破规。",
        ),
        RichHistoricalEpisode(
            "JPN-2012", "JPN", 2012, "2012 底", "长期失血倒逼“安倍经济学”三支箭打破通缩教条",
            EnvironmentState(0.40, 0.78, 2.0, False, "", 0.58, 0.86, 0.82, 0.78, 0.29,
                             "连续二十年通缩与东亚竞争", 0.75, 0.50, 0.50, 0.30, 0.70, 0.85),
            0, _act(0.40, 0.64, 0.28, 0.80),
            "真实部门长期失去三十年耗尽忍耐垫（0.29），大选窗口促成危机倒逼货币大松绑。",
        ),
        RichHistoricalEpisode(
            "DEU-2011", "DEU", 2011, "2011", "欧债危机向南欧输出严苛财政紧缩规则（债务刹车）",
            EnvironmentState(0.62, 0.48, 20.0, False, "", 0.32, 0.44, 0.38, 0.45, 0.64,
                             "希腊/南欧高赤字成员国", 2.20, 0.35, 0.40, 0.52, 0.68, 0.15),
            1, _act(0.78, 0.46, 0.68, 0.34),
            "ISFJ 规则工程师面对南欧债务违约，依托高实力不对称向区内强行输出德国财政纪律。",
        ),
        RichHistoricalEpisode(
            "DEU-2022", "DEU", 2022, "2022", "俄乌断气触发“时代转折”千亿特别国防与能源补贴动员",
            EnvironmentState(0.86, 0.66, 28.0, True, "能源命脉断供", 0.56, 0.52, 0.54, 0.58, 0.50,
                             "俄罗斯能源断供与美欧对俄制裁", 0.75, 0.42, 0.35, 0.78, 0.52, 0.15),
            1, _act(0.68, 0.76, 0.64, 0.30),
            "外部物理断供触及战后安全依赖死穴，即便是多党否决摩擦体系也被迫破例财政动员。",
        ),
        RichHistoricalEpisode(
            "DEU-2024", "DEU", 2024, "2024", "工业外流与联合政府内耗下滞后温和修补与对华贸易防卫",
            EnvironmentState(0.55, 0.68, 8.0, False, "", 0.54, 0.58, 0.68, 0.62, 0.46,
                             "全球制造业竞争与高电价", 0.85, 0.40, 0.45, 0.60, 0.62, 0.15),
            1, _act(0.66, 0.50, 0.54, 0.44),
            "低 veto_concentration（0.30）导致面对工业空心化转弯极其迟缓，仍停留在高合规摩擦惯性。",
        ),
    ]
    episodes.sort(key=lambda e: (e.year, e.episode_id))
    # Ensure negative-control regressor is orthogonal deterministic noise (zero target correlation)
    for idx, ep in enumerate(episodes):
        ep.observed_env.spurious_noise_signal = 0.85 if (idx % 2 == 0) else 0.15
    return episodes
