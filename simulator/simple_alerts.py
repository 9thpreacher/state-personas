"""Bilingual (ZH/EN) Jargon-Free Personality Forecast Alerts & 8-Nation Pulse Builder.

Shared cleanly between the 2-feature Web UI (`GET /api/simple-alerts?lang=zh|en`)
and the cross-agent `state-personas` Skill CLI.
"""

from __future__ import annotations

from typing import Any, Dict

from simulator.benchmarks_pipeline import fetch_academic_benchmarks
from simulator.event_oracle import PLAIN_PERSONA_PROFILES, PLAIN_PERSONA_PROFILES_EN
from simulator.fred_gdelt_pipeline import (
    fetch_fred_quarterly_panel,
    fetch_gdelt_bilateral_stream,
    load_cached_fred_panel,
    load_cached_gdelt_stream,
)
from simulator.llm_enhancer import resolve_llm_config
from simulator.multination_panel import fetch_multination_panel_cache, load_or_run_multination_lab
from simulator.unified_forecaster import run_unified_benchmark_suite

_SIMPLE_ALERTS_CACHE: Dict[str, Dict[str, Any]] = {}


def build_simple_alerts_payload(refresh: bool = False, lang: str = "zh") -> Dict[str, Any]:
    """Build streamlined bilingual (zh/en) payload: plain-language personality alerts + 8-nation pulse."""
    norm_lang = "en" if (lang or "zh").lower().startswith("en") else "zh"
    if refresh:
        _SIMPLE_ALERTS_CACHE.clear()
        try:
            fetch_fred_quarterly_panel(save_cache=True)
            fetch_gdelt_bilateral_stream(hours_back=72, step_hours=4, save_cache=True)
            fetch_academic_benchmarks(download_fresh=True, save_cache=True)
            fetch_multination_panel_cache(save_cache=True)
            load_or_run_multination_lab(force_refresh=True, n_perm=120)
        except Exception:
            pass
    elif norm_lang in _SIMPLE_ALERTS_CACHE:
        return _SIMPLE_ALERTS_CACHE[norm_lang]

    fred = load_cached_fred_panel() or {}
    gdelt = load_cached_gdelt_stream() or {}
    unified = run_unified_benchmark_suite()
    mn = load_or_run_multination_lab(force_refresh=False)

    st = fred.get("series_status", {})
    dg = unified["live_daily_nowcast"].get("gpr_daily", {})
    dt = unified["live_daily_nowcast"].get("tpu_daily", {})
    m213 = unified["monthly_213m_benchmarks"]["results"]
    gdelt_fric = float(gdelt.get("gdelt_friction_index", 0.30))
    fed_r = st.get("FEDFUNDS", {}).get("latest_value", 3.9)
    usd_cny = st.get("DEXCHUS", {}).get("latest_value", 6.7)
    us_unemp = st.get("UNRATE", {}).get("latest_value", 4.0)
    tpu_now = float(dt.get("tpu_daily", 150.0) or 150.0)
    gpr_now = float(dg.get("gprd", 130.0) or 130.0)
    is_en = norm_lang == "en"

    if is_en:
        trusted_sources = [
            {
                "name": "Official Rates & Currency",
                "detail": f"US policy rate {fed_r}% · Yuan {usd_cny}/USD · US unemployment {us_unemp}%",
                "updated": fred.get("fetched_at_utc", "synced"),
            },
            {
                "name": "Global News Friction",
                "detail": f"{gdelt.get('event_count', 0)} US-China events (72h) · material conflict {'low' if gdelt_fric < 0.4 else ('moderate' if gdelt_fric < 0.6 else 'high')}",
                "updated": gdelt.get("latest_gdelt_slot_utc", "synced"),
            },
            {
                "name": "Trade Tension Monitor",
                "detail": f"Currently {'elevated' if tpu_now >= 180 else ('tight' if tpu_now >= 120 else 'calm')} (as of {dt.get('latest_date', 'recent')})",
                "updated": dt.get("latest_date", "synced"),
            },
            {
                "name": "Geopolitical Risk Monitor",
                "detail": f"Currently {'elevated' if gpr_now >= 160 else ('routine' if gpr_now >= 95 else 'quiet')} (as of {dg.get('latest_date', 'recent')})",
                "updated": dg.get("latest_date", "synced"),
            },
        ]
    else:
        trusted_sources = [
            {
                "name": "官方宏观与汇率",
                "detail": f"美元利率 {fed_r}% · 人民币汇率 {usd_cny} · 美国失业率 {us_unemp}%",
                "updated": fred.get("fetched_at_utc", "已同步"),
            },
            {
                "name": "全球新闻冲突热度",
                "detail": f"近 3 天中美互动 {gdelt.get('event_count', 0)} 起 · 实质冲突偏{'低' if gdelt_fric < 0.4 else ('中' if gdelt_fric < 0.6 else '高')}",
                "updated": gdelt.get("latest_gdelt_slot_utc", "已同步"),
            },
            {
                "name": "国际贸易紧张度监测",
                "detail": f"当前处于{'明显偏高区间' if tpu_now >= 180 else ('中度偏紧区间' if tpu_now >= 120 else '相对温和区间')}（截至 {dt.get('latest_date', '近日')}）",
                "updated": dt.get("latest_date", "已同步"),
            },
            {
                "name": "全球地缘风险监测",
                "detail": f"当前处于{'偏高戒备区间' if gpr_now >= 160 else ('常规波动区间' if gpr_now >= 95 else '低位平稳区间')}（截至 {dg.get('latest_date', '近日')}）",
                "updated": dg.get("latest_date", "已同步"),
            },
        ]

    alerts = []
    for lf in unified["live_validated_forecasts"]:
        p = float(lf["prob_calibrated"])
        dl = lf["domain_label"]
        if p >= 0.60:
            lvl, lvl_lbl = "HIGH", ("High Alert" if is_en else "重点提醒")
        elif p >= 0.45:
            lvl, lvl_lbl = "MEDIUM", ("Watch Closely" if is_en else "持续观察")
        else:
            lvl, lvl_lbl = "LOW", ("Relatively Calm" if is_en else "相对平稳")

        if "贸易" in dl:
            acc_pct = int(round(m213["monthly_jtpu"]["multi_signal"]["at_050"]["accuracy"] * 100))
            if is_en:
                short_dom = "US-China Trade & Tariffs"
                rel_tag = f"Strong track record (~{acc_pct}% historical hit rate)"
                if p >= 0.55:
                    title = "US-China trade friction likely stays elevated next quarter: push, retaliate, keep negotiating"
                    persona_lens = "The United States (Rule-Breaking Entrepreneur) instinctively raises tariff and tech pressure first for leverage; China (Conservative Patriarch) avoids flipping the table first, yet refuses to bend on pride or core lines."
                    do_act = "Expect recurring US tariff/export-list pressure met with calibrated Chinese countermeasures (critical minerals, targeted ag/tech hits) while quietly guarding export cash flows."
                    dont_act = "Neither side is likely to leap straight to total decoupling—nor deliver a sweeping tariff rollback overnight."
                else:
                    title = "US-China trade tensions show room to cool into a pragmatic bargaining window"
                    persona_lens = "Both sides face hard economic math: Washington fears renewed inflation, while Beijing (Conservative Patriarch) prefers predictable cash flows whenever red lines are intact."
                    do_act = "Expect targeted tariff carve-outs, working-group talks, and deal-making to stabilize supply chains."
                    dont_act = "Unlikely to see an abrupt, sweeping new tariff blitz out of nowhere in the immediate term."
                evidence = f"Recent trade-tension monitors remain elevated with US pressure signals leading Chinese retaliation ({p*100:.0f}% odds)."
            else:
                short_dom = "中美经贸与关税"
                rel_tag = f"把握较高 · 长期同类追踪约 {acc_pct}% 对路"
                if p >= 0.55:
                    title = "未来一季度中美贸易摩擦大概率继续升温，呈现“边打边谈、互试底线”"
                    persona_lens = "美国（掀桌创业狂型）习惯先抬高关税和限制价码逼对方让步；中国（保守严父型）不会主动先掀桌，但绝不肯在面子和底线上服软。"
                    do_act = "美方大概率继续用关税或限制清单反复施压；中方会做精准对等回击（如关键供应链/农产品定点反制），同时暗中护住外贸基本盘。"
                    dont_act = "双方都不太可能一步走向全面彻底断交，但短期内也难看到彻底取消关税的大妥协。"
                else:
                    title = "未来一季度中美经贸摩擦有望暂缓，进入务实谈条件的窗口期"
                    persona_lens = "双方手头都有经济账要算：美国顾忌通胀反弹，中国（保守严父型）在底线未被踩穿时天生偏好确定性现金流。"
                    do_act = "大概率出现阶段性对话、定向豁免或稳住双边订单的务实动作。"
                    dont_act = "短期内大概率不会无端再加一轮极限全面关税。"
                evidence = f"近期全球贸易紧张度指标仍偏高，且美方先手施压信号领先于中方回击，驱动模型给出 {p*100:.0f}% 的升温判断。"
        elif "经济" in dl:
            acc_pct = int(round(m213["monthly_cn_epu"]["multi_signal"]["at_050"]["accuracy"] * 100))
            if is_en:
                short_dom = "China Domestic Policy & Growth"
                rel_tag = f"Moderate confidence (~{acc_pct}% historical hit rate)"
                if p >= 0.55:
                    title = "Domestic economic strain stays heavy: expect targeted stabilization, not reckless stimulus"
                    persona_lens = "China (Conservative Patriarch) feels tight cash buffers and elevated risk anxiety. What this personality fears most isn't slower growth—it's losing financial control."
                    do_act = "Prioritize local-debt restructuring, targeted consumption subsidies, job stabilization, and measured easing to put a floor under growth."
                    dont_act = "Unlikely to unleash a no-guardrails credit flood; debt and currency discipline remain tightly policed."
                else:
                    title = "Domestic policy pressure eases slightly: focus shifts to executing existing support"
                    persona_lens = "When buffers stay above warning floors, a Conservative Patriarch prefers steady execution over dramatic mid-course pivots."
                    do_act = "Stay on course with existing industrial-upgrade and debt-resolution plans."
                    dont_act = "Unlikely to roll out surprise emergency stimulus packages."
                evidence = f"Heavy domestic credit loads alongside {fed_r}% US policy rates keep Beijing's stabilization workload high."
            else:
                short_dom = "国内经济与稳增长政策"
                rel_tag = f"中等把握 · 长期同类追踪约 {acc_pct}% 对路"
                if p >= 0.55:
                    title = "国内经济承压仍偏重，未来一季度大概率加码“托底防失速”，但不会大水漫灌"
                    persona_lens = "中国（保守严父型）当下手头余粮偏紧、防风险神经绷得很紧。这种性格最怕的不是增长慢一点，而是“失控出乱子”。"
                    do_act = "优先推进财政化债、定向促消费补贴、稳就业和温和宽松，先守住经济不失速的底线。"
                    dont_act = "不大可能搞无底线强刺激，地方债、金融杠杆和汇率防线仍会攥得很紧。"
                else:
                    title = "国内经济政策压力阶段性缓和，大概率以落实存量政策、观察效果为主"
                    persona_lens = "在压力未逼近警戒线时，保守严父性格偏好按既定规划节奏推进，不轻易临时大改航向。"
                    do_act = "维持稳健托底节奏，重点把精力放回产业升级和结构化债。"
                    dont_act = "短期不太可能出台打破常规的超预期大刺激。"
                evidence = f"当前国内信贷负担偏重、美元利率维持 {fed_r}% 形成外部掣肘，推动国内稳增长应对压力保持高位。"
        elif "地缘" in dl:
            acc_pct = int(round(m213["monthly_gprc_chn"]["multi_signal"]["at_050"]["accuracy"] * 100))
            if is_en:
                short_dom = "Regional Geopolitics & Security"
                rel_tag = f"Moderate confidence (~{acc_pct}% historical hit rate)"
                if p >= 0.55:
                    title = "Security friction signals rising: watch closely for red-line tests triggering sharp deterrence"
                    persona_lens = "Whenever outside moves approach sovereignty or core security taboos, the Conservative Patriarch drops commercial math immediately to enforce deterrence."
                    do_act = "Expect stepped-up military drills, blunt diplomatic warnings, and visible deterrence signaling."
                    dont_act = "Will not soften sovereignty stances simply to calm markets."
                else:
                    title = "Near-term odds of major military escalation stay low: deterrence without open conflict"
                    persona_lens = "With domestic stabilization demanding full attention, China (Conservative Patriarch) strongly dislikes uncontrollable external wars unless a core red line is directly breached."
                    do_act = "Maintain routine patrols, exercises, and firm rhetoric to prevent rivals from misreading resolve—while keeping focus on domestic growth."
                    dont_act = "Unlikely to initiate an unprovoked spiral; the instant tripwire remains direct sovereignty or full-scale tech-blockade shocks."
                evidence = f"Material conflict makes up only {gdelt.get('material_conflict_ratio', 0)*100:.1f}% of recent 72h news flow, keeping security risk within routine bounds."
            else:
                short_dom = "周边地缘与安全局势"
                rel_tag = f"中等把握 · 长期同类追踪约 {acc_pct}% 对路"
                if p >= 0.55:
                    title = "未来一季度周边安全摩擦存在升温苗头，须警惕红线试探引发硬反制"
                    persona_lens = "一旦外部动作逼近主权或核心安全禁忌，保守严父性格会立刻把“经济算账”让位于“守底线立威”。"
                    do_act = "大概率加大军演威慑、外交强硬表态与反制演练，绝不允许外部误判底线。"
                    dont_act = "不会为了缓和气氛而在核心主权立场上做模糊退让。"
                else:
                    title = "短期爆发高烈度安全冲突概率偏低，处于“外紧内稳、以威慑代开火”窗口"
                    persona_lens = "中国（保守严父型）当前国内稳增长任务重，在没被直接踩中主权或全面断供死穴前，极度厌恶不可控的外部消耗战。"
                    do_act = "保持常态化演训和强硬外交表态（对外立威防被看轻），同时把主要精力留在稳内部经济。"
                    dont_act = "不会主动挑起失控升级；唯一会瞬间翻脸的红线是外部直接破防主权或核心科技全面封锁。"
                evidence = f"近 3 天中美新闻流里实质冲突占比仅 {gdelt.get('material_conflict_ratio', 0)*100:.1f}%，周边地缘热度处于常规可控区间。"
        else:
            if is_en:
                short_dom = "Major Political Congress"
                rel_tag = "Reference only (opaque internal agenda; personality-inertia baseline)"
                title = "March 2027 National Congress likely balances 'security floor + measured growth' over radical shifts"
                persona_lens = "Heading into flagship political gatherings, a Conservative Patriarch's bias for order, continuity, and risk control intensifies."
                do_act = "Pair tech self-reliance and security guardrails with pragmatic, moderate domestic-demand support."
                dont_act = "Unlikely to unveil radical, unhedged deregulation or sudden ideological lurches."
                evidence = "About 2 months away; because internal congress deliberations are opaque, odds stay anchored near balanced personality inertia."
            else:
                short_dom = "重要政治大会走向"
                rel_tag = "仅供参考 · 内部议程不透明，仅按性格惯性判断"
                title = "2027年3月全国两会大概率走“安全兜底 + 温和稳增长”双轨平衡，难现单边激进转向"
                persona_lens = "一到重要政治大会节点，保守严父性格的“求稳、保秩序、防出格”惯性会比平时更强，激进实验往往先让位于可控与安全。"
                do_act = "一手继续强调科技自主和底线安全，一手给温和扩内需与民生托底政策，两边兼顾。"
                dont_act = "大概率不会在大会上释放彻底放手不管风险的激进转向信号。"
                evidence = "距两会约 2 个月；由于大会内部博弈外界难直接观测，系统老实按中性概率叠加性格惯性给出平衡判断。"

        alerts.append(
            {
                "level": lvl,
                "level_label": lvl_lbl,
                "domain": short_dom,
                "title": title,
                "persona_lens": persona_lens,
                "do_action": do_act,
                "dont_action": dont_act,
                "reason": evidence,
                "target_date": lf["target_date"],
                "months_left": lf["dynamic_months_to_event"],
                "probability": p,
                "ci_80_low": lf["ci_80_low"],
                "ci_80_high": lf["ci_80_high"],
                "reliability_tag": rel_tag,
            }
        )
    alerts.sort(key=lambda x: x["probability"], reverse=True)

    action_hint_zh = {
        "CHN": "内保稳盘化债、外防脱钩失控，不踩红线则务实算账",
        "USA": "通胀与筹码并重，高频出牌施压、遇市场痛点再谈交易",
        "RUS": "高通胀下继续硬扛制裁，宁损经济绝不退安全底线",
        "DEU": "制造业承压下按章保守微调，力保能源与主要贸易链",
        "JPN": "紧盯汇率和物价波动，政策小步试探、紧跟同盟步调",
        "GBR": "财政偏紧、看债市脸色精算利弊，外交灵活务实",
        "IND": "靠高增速底气在大国之间多头要价，严护本土产业",
        "SGP": "嗅到外部风浪立刻强化中立避风港地位，抢接外溢资金",
    }
    action_hint_en = {
        "CHN": "Stabilize home economy & debt; stay pragmatic unless red lines are hit",
        "USA": "Press leverage loudly; pivot to deal-making when markets or inflation bite",
        "RUS": "Endure high inflation and sanctions; refuse concessions on security lines",
        "DEU": "Cautious rule-bound adjustments to protect core industry and energy",
        "JPN": "Incremental currency/rate steps while staying anchored to allies",
        "GBR": "Watch bond-market discipline closely; stay nimble across trade blocs",
        "IND": "Leverage growth momentum to bargain with all blocs and shield local firms",
        "SGP": "Double down on neutral safe-haven credibility to capture capital inflows",
    }

    pulse_out = []
    for row in mn.get("live_8nation_2027q1_monitor", []):
        iso = row["iso"]
        prof = (PLAIN_PERSONA_PROFILES_EN if is_en else PLAIN_PERSONA_PROFILES).get(
            iso, PLAIN_PERSONA_PROFILES_EN["CHN"] if is_en else PLAIN_PERSONA_PROFILES["CHN"]
        )
        p_wui = float(row.get("p_2027q1_wui_surge") or 0.5)
        p_gpr = row.get("p_2027q1_gpr_surge")
        cpi = float(row.get("latest_cpi_yoy") or 0.0)
        if (p_gpr is not None and p_gpr >= 0.42) or cpi >= 6.0:
            mood, mood_cls = ("High Tension" if is_en else "高压偏硬"), "danger"
        elif p_wui >= 0.70 or abs(cpi) >= 3.0:
            mood, mood_cls = ("Tight & Alert" if is_en else "压力偏紧"), "high"
        else:
            mood, mood_cls = ("Steady" if is_en else "总体平稳"), "low"

        pulse_out.append(
            {
                **row,
                "display_name": prof["name"] if is_en else row["name_zh"],
                "persona_nickname": prof["nickname"],
                "mood_label": mood,
                "mood_cls": mood_cls,
                "action_tendency": (action_hint_en if is_en else action_hint_zh).get(iso, prof["tagline"]),
            }
        )

    result = {
        "lang": norm_lang,
        "refreshed": refresh,
        "llm_env_configured": resolve_llm_config() is not None,
        "updated_at_utc": fred.get("fetched_at_utc") or mn.get("generated_at_utc"),
        "trusted_sources": trusted_sources,
        "alerts": alerts,
        "global_8_pulse": pulse_out,
    }
    _SIMPLE_ALERTS_CACHE[norm_lang] = result
    return result
