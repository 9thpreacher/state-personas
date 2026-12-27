"""Curated 1998-2026 China (CHN) historical episodes for recursive backtesting."""

from __future__ import annotations

from typing import List

from simulator.models import EnvironmentState, HistoricalEpisode


def get_china_episodes() -> List[HistoricalEpisode]:
    """Return 10 canonical China decision episodes (1998-2026).

    Outcome encoding:
      1 = Hardline state control / non-devaluation / sovereign intervention / tech-mineral counter-strike
      0 = Market-opening concession / regulatory relaxation / tactical truce
    """
    return [
        HistoricalEpisode(
            episode_id="CHN-1998",
            year_label="1998",
            title="亚洲金融危机死守汇率 8.28",
            observed_env=EnvironmentState(
                external_shock=0.78,
                proxy_stress=0.68,
                months_to_cycle_node=18.0,
                trauma_trigger=False,
                misery_index=0.56,
                debt_service_ratio=0.18,
                fiscal_tightness=0.35,
                asset_wealth_drag=0.40,
                real_cushion=0.56,
            ),
            actual_outcome=1,
            actual_summary="顶住邻国货币腰斩与出口剧痛，宣布人民币绝不贬值并配合大规模国债基建托底。",
            true_driver_hint="ISTJ 控制回避型严父极度畏惧恶性通胀与香港金融失控，以强内隐定力硬扛外部汇率冲击。",
            driver_polarity=1,
        ),
        HistoricalEpisode(
            episode_id="CHN-2001",
            year_label="2001",
            title="让渡关税壁垒签署高标准入世（WTO）",
            observed_env=EnvironmentState(
                external_shock=0.30,
                proxy_stress=0.40,
                months_to_cycle_node=12.0,
                trauma_trigger=False,
                # Observable 1999-2001 macro priors: SOE layoffs, fiscal squeeze & depleted real cushion
                misery_index=0.72,
                debt_service_ratio=0.42,
                fiscal_tightness=0.76,
                asset_wealth_drag=0.68,
                real_cushion=0.29,
                # Hindsight residual notes:
                unobserved_proxy_stress=0.25,
                structural_relief_signal=0.78,
            ),
            actual_outcome=0,
            actual_summary="承受农业与老工业剧痛，签下苛刻开放协议正式加入 WTO 融入全球化。",
            true_driver_hint=(
                "1999-2001 年内部国企亏损与就业压力已逼近旧体制承载上限，决策层判定唯有借外资与外部规则倒逼改革，"
                "才能保住长期工业底座（属于第二层代理指标倒逼的战略性让步，同时轻微提升后期开放度先验）。"
            ),
            driver_polarity=-1,
        ),
        HistoricalEpisode(
            episode_id="CHN-2008",
            year_label="2008",
            title="全球金融海啸推出四万亿基建托底",
            observed_env=EnvironmentState(
                external_shock=0.88,
                proxy_stress=0.72,
                months_to_cycle_node=24.0,
                trauma_trigger=False,
                # 2008 low debt-service & ample fiscal space enabled the massive 4-trillion stimulus
                misery_index=0.64,
                debt_service_ratio=0.22,
                fiscal_tightness=0.20,
                asset_wealth_drag=0.48,
                real_cushion=0.72,
            ),
            actual_outcome=1,
            actual_summary="外需骤停导致两千万农民工返乡，果断拍出四万亿财政与基建投资保住就业底盘。",
            true_driver_hint="外部系统性冲击叠加内部就业代理指标警报，迅速激活国家工程动员机制。",
            driver_polarity=1,
        ),
        HistoricalEpisode(
            episode_id="CHN-2015",
            year_label="2015",
            title="供给侧改革与金融去杠杆强监管",
            observed_env=EnvironmentState(
                external_shock=0.35,
                proxy_stress=0.66,
                months_to_cycle_node=22.0,
                trauma_trigger=False,
                misery_index=0.44,
                debt_service_ratio=0.68,
                fiscal_tightness=0.50,
                asset_wealth_drag=0.58,
                real_cushion=0.52,
            ),
            actual_outcome=1,
            actual_summary="针对影子银行、P2P 与过剩重工业产能踩下急刹车，主动收缩高杠杆泡沫。",
            true_driver_hint="地方债与金融空转内部风险触发控制回避警报，严父主动出手清理隐患。",
            driver_polarity=1,
        ),
        HistoricalEpisode(
            episode_id="CHN-2018",
            year_label="2018",
            title="美方技术断供后启动全产业链“备胎动员”",
            observed_env=EnvironmentState(
                external_shock=0.82,
                proxy_stress=0.52,
                months_to_cycle_node=18.0,
                trauma_trigger=True,
                trauma_tag="卡脖子断供创伤红线",
                misery_index=0.42,
                debt_service_ratio=0.62,
                fiscal_tightness=0.44,
                asset_wealth_drag=0.42,
                real_cushion=0.58,
            ),
            actual_outcome=1,
            actual_summary="芯片清单触发安全红线，关闭纯商业 ROI 计算，举国补贴半导体、新能源与工业备胎链。",
            true_driver_hint="创伤红线门控激活（gamma 非线性跃升），长期安全自主压倒短期贸易妥协。",
            driver_polarity=1,
        ),
        HistoricalEpisode(
            episode_id="CHN-2021",
            year_label="2021",
            title="叫停大型平台上市与“三条红线”房企强整顿",
            observed_env=EnvironmentState(
                external_shock=0.20,
                proxy_stress=0.35,
                months_to_cycle_node=14.0,
                trauma_trigger=False,
                misery_index=0.38,
                debt_service_ratio=0.74,
                fiscal_tightness=0.42,
                asset_wealth_drag=0.55,
                real_cushion=0.50,
                # Hindsight: hidden systemic financial leverage & household education-debt pressure + data control panic
                unobserved_proxy_stress=0.52,
            ),
            actual_outcome=1,
            actual_summary="在看似无外部迫近危机下骤然出拳整顿互联网金融杠杆、房地产高负债与教培行业。",
            true_driver_hint=(
                "台面宏观数据尚可，但“数据安全边界+民企金融高杠杆+家庭育儿焦虑”三项隐性内部代理指标已亮红灯；"
                "叠加入世后略微上调的开放度先验低估了严父的控制回摆（第二层隐性代理指标+第三层微调C/N）。"
            ),
            driver_polarity=1,
        ),
        HistoricalEpisode(
            episode_id="CHN-2022",
            year_label="2022",
            title="2022 年底刚性管控全面转向开放",
            observed_env=EnvironmentState(
                external_shock=0.25,
                proxy_stress=0.45,
                months_to_cycle_node=1.0,  # Peak Polity Tide around late-2022 transition
                trauma_trigger=False,
                # Observable 2022 macro priors: youth unemployment, fiscal depletion & exhausted real cushion
                misery_index=0.72,
                debt_service_ratio=0.76,
                fiscal_tightness=0.80,
                asset_wealth_drag=0.74,
                real_cushion=0.27,
                # Hindsight residual notes:
                unobserved_proxy_stress=0.45,
                structural_relief_signal=0.88,
            ),
            actual_outcome=0,
            actual_summary="在极高政体潮汐节点过后，迅速撤销持续三年的刚性封控并全面转向拼经济。",
            true_driver_hint=(
                "政体潮汐叠加高尽责基线让事前模型高估管控惯性；复盘揭示地方财政现金流干涸、"
                "青年失业与服务业失血已逼近内隐信用底线，迫使严父果断弃子止损（第二层代理指标突破）。"
            ),
            driver_polarity=-1,
        ),
        HistoricalEpisode(
            episode_id="CHN-2024",
            year_label="2024",
            title="白名单托底地产与新质生产力集中动员",
            observed_env=EnvironmentState(
                external_shock=0.65,
                proxy_stress=0.74,
                months_to_cycle_node=10.0,
                trauma_trigger=False,
                # 2024: high DSR & property drag + unilateral visa-free signaling alongside inward fiscal consolidation
                misery_index=0.60,
                debt_service_ratio=0.76,
                fiscal_tightness=0.68,
                asset_wealth_drag=0.74,
                real_cushion=0.44,
            ),
            actual_outcome=1,
            actual_summary="面对美欧 100% 电动车关税与地方化债压力，用国家白名单信贷与产业政策托底制造业升级。",
            true_driver_hint="内部地产出清与外部关税压迫形成双轮驱动，延续国家工程化动员应对。",
            driver_polarity=1,
        ),
        HistoricalEpisode(
            episode_id="CHN-2025A",
            year_label="2025 上半年",
            title="DeepSeek 算力突围与重稀土反制三位数关税",
            observed_env=EnvironmentState(
                external_shock=0.92,
                proxy_stress=0.68,
                months_to_cycle_node=16.0,
                trauma_trigger=True,
                trauma_tag="三位数关税与高端算力围堵",
                misery_index=0.58,
                debt_service_ratio=0.74,
                fiscal_tightness=0.66,
                asset_wealth_drag=0.68,
                real_cushion=0.43,
            ),
            actual_outcome=1,
            actual_summary="靠低成本开源算法破局 AI 封锁，同时拧紧重稀土、永磁体与镓锗出口管制反击。",
            true_driver_hint="创伤红线再次触发非对称物理反制与工程替代双轨输出。",
            driver_polarity=1,
        ),
        HistoricalEpisode(
            episode_id="CHN-2025B",
            year_label="2025 年底",
            title="釜山框架阶段性关税休战与管制暂缓",
            observed_env=EnvironmentState(
                external_shock=0.58,
                proxy_stress=0.62,
                months_to_cycle_node=10.0,
                trauma_trigger=False,
                misery_index=0.62,
                debt_service_ratio=0.75,
                fiscal_tightness=0.70,
                asset_wealth_drag=0.68,
                real_cushion=0.39,
                # Hindsight: unexpected mutual US-China de-escalation offer at Busan after supply-chain pain
                unmodeled_black_swan=-0.35,
                unobserved_proxy_stress=0.05,
                structural_relief_signal=0.60,
            ),
            actual_outcome=0,
            actual_summary="双方均感受到物理断链痛感，在釜山框架下达成阶段性关税与稀土管制互缓休战（后延至 2027）。",
            true_driver_hint=(
                "外部硬碰撞后美方因稀土与供应链痛感意外释放阶段性退让信号（突发外部缓和变量），"
                "严父在守住核心自主底线前提下顺势接受战术休战（第一层外部变化解释，性格基线不变）。"
            ),
            driver_polarity=-1,
        ),
    ]
