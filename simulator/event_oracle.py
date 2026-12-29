"""Black-Swan / Event Reaction Predictor & Personality-Based Causal Reasoner.

Takes ANY real-time headline or hypothetical Black Swan event -> updates China's
current objective state -> predicts both immediate 4D action shifts and 8-quarter
trajectory -> produces a structured psychological/personality causal explanation.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from simulator.closed_loop import (
    DynamicEnvironment,
    FineGrainedShock,
    compile_fine_grained_shocks,
    run_china_closed_loop,
)
from simulator.domain_playbooks import get_domain_playbook
from simulator.engine import (
    _clamp,
    compute_asymmetric_extraction_signaling,
    compute_effective_ocean,
    compute_esi,
    load_nation_card,
    predict_multidimensional_response,
)
from simulator.live_feeds import EVENT_DOMAIN_LABELS, fetch_live_macro_snapshot, parse_event_text_to_shock
from simulator.llm_enhancer import llm_narrate_judgment, llm_parse_event
from simulator.models import EnvironmentState
from simulator.multination_panel import EIGHT_NATIONS, load_cached_multination_panel

_BIBLE_CARDS_PATH = Path(__file__).resolve().parent.parent / "00-bible" / "nation-cards.json"

PLAIN_PERSONA_PROFILES: Dict[str, Dict[str, str]] = {
    "CHN": {
        "nickname": "保守严父型",
        "tagline": "极重秩序与可控感、最怕系统失控、被踩红线绝不低头，但平时算实用大账",
        "redline_plain": "主权领土底线或核心科技/供应链被全面卡脖子",
        "hardline_do": "立刻对外精准反制（如对等关税、关键矿产或供应链卡点回击），同时集中资源强推自主替代",
        "control_do": "对内加强金融、舆论与产业链风控，先确保底盘不乱、不发生踩踏",
        "open_do": "借外部台阶务实稳外贸、扩免签或给民企松绑，优先把确定性现金流抓回手里",
        "crunch_do": "国内余粮吃紧时会克制无休止硬扛，转而加码财政托底和务实促消费来保基本盘",
    },
    "USA": {
        "nickname": "掀桌创业狂型",
        "tagline": "习惯高举高打、敢先掀桌子重定规则，容错率高但极度看重选票、通胀和金融霸权",
        "redline_plain": "美元金融主导权受挑战、本土安全遭直接威胁或能源通胀引爆选民怒火",
        "hardline_do": "高调祭出关税大棒、金融制裁或军事威慑，先把筹码和声势拉满逼对手坐回谈判桌",
        "control_do": "动用行政令、战略资源储备与盟友联动，但国内党派和资本市场会剧烈拉扯",
        "open_do": "一旦发现通胀反弹或股市承压，会迅速改口包装成“胜利协议”，务实换取短期红利",
        "crunch_do": "通胀和美债利息压顶时，对外极限施压的耐心会明显缩短，更急着要一个能交差的结果",
    },
    "RUS": {
        "nickname": "偏执硬汉型",
        "tagline": "把地缘安全缓冲看得比GDP重得多，极耐苦、不信西方承诺、被逼墙角宁可掀桌死扛",
        "redline_plain": "核心安全缓冲区被挤压、政权稳定受威胁或能源金融命脉被围堵",
        "hardline_do": "宁可承受高通胀和经济阵痛也不在安全底线上后退，转向强硬军工动员与反制",
        "control_do": "把经济全面切入战时/准战时管控，死守卢布与能源出口的绕道通道",
        "open_do": "仅在对手显露疲态且承认既有筹码时，才可能做阶段性战术停火，但绝不轻易交枪",
        "crunch_do": "外部越加压反而越容易激发硬扛惯性，靠向东/向南寻替代贸易链来硬撑",
    },
    "DEU": {
        "nickname": "规则工程师型",
        "tagline": "信奉规矩、财政纪律和精密制造，极度讨厌失序与大起大落，转向慢但决定后执行稳",
        "redline_plain": "工业能源命脉断裂、欧元区金融失序或欧洲安全防线被直接击穿",
        "hardline_do": "倾向通过欧盟集体规则、合规审查与渐进式去风险来回应，很少单干冲动掀桌",
        "control_do": "严守财政纪律和程序审批，优先保住核心制造业与能源供给安全",
        "open_do": "高度依赖外贸顺差，只要安全警报未拉响，本能上强烈希望保住主要市场的经贸合作",
        "crunch_do": "经济停滞和能源成本高企时，内部联盟容易扯皮内耗，政策转向往往偏保守、偏慢",
    },
    "JPN": {
        "nickname": "谨慎完美主义型",
        "tagline": "极度厌恶风险和出格，外表温和克制、内心焦虑感高，靠小步微调和抱紧同盟求安稳",
        "redline_plain": "海上能源通道受阻、汇率和通胀失控或地区安全平衡剧烈打破",
        "hardline_do": "很少独自正面冲锋，更倾向紧跟盟友步调、悄悄强化防卫预算与供应链备份",
        "control_do": "央行和财务省高度警惕汇率剧烈波动，习惯先口头警告、再小步精准干预",
        "open_do": "对外经贸高度务实，表面维持礼貌克制，暗地里尽量把摩擦控制在商业可承受范围",
        "crunch_do": "一旦通胀或日元压力逼近痛点，容易在“保增长”和“稳汇率”之间反复微调、不敢猛踩刹车",
    },
    "GBR": {
        "nickname": "离岸精算师型",
        "tagline": "精于算大账、最擅长在大国之间平衡下注，表面守传统礼仪，骨子里极其现实灵活",
        "redline_plain": "伦敦金融城资本信心动摇、国债市场遭抛售或核心安全同盟受冲击",
        "hardline_do": "外交上善打精准联合牌（跟紧美欧发声与制裁），但会仔细算账避免伤及自家金融根本",
        "control_do": "高度看重市场和债市脸色，一旦资本用脚投票会迅速纠偏止损",
        "open_do": "为了保住金融和贸易活力，随时愿意灵活调整姿态，向有利可图的市场重新敞开大门",
        "crunch_do": "财政捉襟见肘时，任何耗钱的强硬口号都会迅速让位于现实的预算精算",
    },
    "IND": {
        "nickname": "乐观套利者型",
        "tagline": "自信心爆棚、极擅长在各方大国之间左右逢源要价，对外强硬表态多、落地极其精明",
        "redline_plain": "边境主权受刺激、国内粮食能源价格失控或本土制造业保护防线被击穿",
        "hardline_do": "借外部冲突或摩擦迅速拉高民族情绪和筹码，同时提高关税壁垒保护本土企业",
        "control_do": "优先稳住选民最敏感的食品油价通胀，对跨国企业常采取高调监管加谈判要价",
        "open_do": "哪边给资金、技术和制造业转移就向哪边靠拢，在大国博弈夹缝中最大化套利",
        "crunch_do": "经济遇阻时更倾向用高调产业补贴和外资准入筹码换投资，很少真正自我封闭",
    },
    "SGP": {
        "nickname": "生存型CEO",
        "tagline": "刻在骨子里的危机感、零幻想、极致精明务实——唯一KPI是守住航运与金融命脉活下去",
        "redline_plain": "全球自由贸易航道中断、被迫在大国间彻底选边站队或金融信用受损",
        "hardline_do": "极少情绪化对抗，但涉及核心法治信用和主权安全时出手极快、绝不手软",
        "control_do": "提前通过汇率篮子、主权储备和超前立法筑起防波堤，容错规划极其严密",
        "open_do": "永远第一时间向全球资本和人才释放“这里最安全、最中立、最可预期”的强烈信号",
        "crunch_do": "外部风浪越大，越会加大双向沟通与避风港定位，把别处的恐慌资金吸成自己的增量",
    },
}


PLAIN_PERSONA_PROFILES_EN: Dict[str, Dict[str, str]] = {
    "CHN": {
        "name": "China",
        "nickname": "Conservative Patriarch",
        "tagline": "Prizes order and control above all; hates chaotic surprises; never yields once a red line is crossed, yet calculates pragmatically in normal times",
        "redline_plain": "core sovereignty claims or an all-out stranglehold on critical chips and supply chains",
        "hardline_do": "retaliate with targeted asymmetric levers (reciprocal tariffs, critical minerals, or supply-chain chokepoints) while pouring resources into domestic self-reliance",
        "control_do": "tighten domestic financial, narrative, and supply-chain guardrails first so internal stability never cracks",
        "open_do": "take the off-ramp pragmatically—stabilizing export cash flows, easing business rules, or expanding visa-free and trade ties",
        "crunch_do": "dial back endless confrontation when domestic cash buffers run thin, shifting toward fiscal backstops and targeted consumption support",
    },
    "USA": {
        "name": "United States",
        "nickname": "Rule-Breaking Entrepreneur",
        "tagline": "Loves flipping the table to rewrite the rules; high risk tolerance, yet acutely sensitive to inflation, voter mood, and financial dominance",
        "redline_plain": "challenges to dollar financial primacy, direct homeland threats, or energy inflation igniting voter backlash",
        "hardline_do": "escalate loudly with sweeping tariffs, financial sanctions, or military signaling to maximize leverage before negotiating",
        "control_do": "deploy executive orders, strategic reserves, and allied pressure while navigating fierce partisan and market pushback at home",
        "open_do": "pivot swiftly into a high-profile 'victory deal' once inflation or equity sell-offs start hurting politically",
        "crunch_do": "shorten its tolerance for prolonged standoffs when debt service and living costs squeeze voters, pushing for a fast, sellable win",
    },
    "RUS": {
        "name": "Russia",
        "nickname": "Paranoid Hardliner",
        "tagline": "Values strategic security buffers far above GDP; high pain tolerance; deeply distrusts outside assurances and digs in harder when cornered",
        "redline_plain": "encroachment on its security buffer, regime stability threats, or encirclement of its energy and financial lifelines",
        "hardline_do": "absorb steep inflation and economic pain without retreating on security lines, leaning harder into wartime mobilization and counter-pressure",
        "control_do": "lock the economy into tight wartime controls while protecting alternate energy and trade corridors",
        "open_do": "consider only a tactical pause if rivals show fatigue and recognize existing leverage—never a unilateral climbdown",
        "crunch_do": "respond to external pressure with defiant endurance, rerouting trade eastward and southward rather than yielding",
    },
    "DEU": {
        "name": "Germany",
        "nickname": "Rule-Bound Engineer",
        "tagline": "Anchored in procedure, fiscal discipline, and precision industry; despises disorder; slow to pivot, but methodical once committed",
        "redline_plain": "industrial energy cutoff, Eurozone financial breakdown, or direct breach of European security",
        "hardline_do": "respond through collective EU legal frameworks, compliance screening, and gradual de-risking rather than impulsive unilateral moves",
        "control_do": "guard fiscal rules and formal procedures while prioritizing industrial power supply and core manufacturing",
        "open_do": "protect major export corridors pragmatically whenever core security alarms are not flashing",
        "crunch_do": "move cautiously amid coalition friction when industry stalls, avoiding dramatic fiscal gambles",
    },
    "JPN": {
        "name": "Japan",
        "nickname": "Cautious Perfectionist",
        "tagline": "Deeply risk-averse; polite and restrained outside, high underlying anxiety inside; relies on tiny incremental adjustments and tight alliance anchoring",
        "redline_plain": "disrupted maritime energy lanes, runaway currency/inflation swings, or sharp regional security shocks",
        "hardline_do": "avoid solo brinkmanship, instead quietly aligning with allies while upgrading defense readiness and supply-chain backups",
        "control_do": "watch currency swings nervously—leading with verbal warnings before executing measured, calibrated market steps",
        "open_do": "keep commercial ties smooth and polite on the surface while containing friction within manageable business bounds",
        "crunch_do": "tiptoe delicately between supporting growth and defending the yen rather than slamming the brakes",
    },
    "GBR": {
        "name": "United Kingdom",
        "nickname": "Offshore Actuary",
        "tagline": "Masters the art of balancing great powers; steeped in tradition on the surface, ruthlessly pragmatic and market-conscious underneath",
        "redline_plain": "loss of City of London capital confidence, gilt market sell-offs, or threats to core security alliances",
        "hardline_do": "coordinate sharp diplomatic and sanctions signaling with US/European partners while carefully shielding London's financial core",
        "control_do": "listen closely to bond markets and capital flows, reversing course swiftly whenever investors punish fiscal missteps",
        "open_do": "stay nimble and reopen commercial doors selectively whenever fresh growth and capital inflows are on the table",
        "crunch_do": "let hard fiscal math override costly rhetoric whenever budget headroom tightens",
    },
    "IND": {
        "name": "India",
        "nickname": "Optimistic Arbitrageur",
        "tagline": "High self-confidence; thrives by playing major powers off each other for maximum leverage; loud public posture paired with sharp commercial bargaining",
        "redline_plain": "border sovereignty provocations, food/fuel inflation spikes hurting voters, or threats to domestic manufacturing protection",
        "hardline_do": "rally nationalist leverage quickly while raising protective tariffs and regulatory demands on foreign players",
        "control_do": "prioritize voter-sensitive food and energy prices while driving tough bargains with multinationals",
        "open_do": "lean toward whichever bloc brings capital, technology, and factory investment—maximizing multi-aligned arbitrage",
        "crunch_do": "use market-access incentives and industrial subsidies to extract better deals rather than closing itself off",
    },
    "SGP": {
        "name": "Singapore",
        "nickname": "Survival CEO",
        "tagline": "Zero illusions and permanent existential vigilance; single-mindedly focused on keeping shipping, trade, and financial trust rock-solid",
        "redline_plain": "global shipping-lane disruption, forced binary alignment between superpowers, or erosion of legal/financial credibility",
        "hardline_do": "avoid emotional posturing, yet act swiftly and uncompromisingly whenever core rule-of-law or sovereign security is tested",
        "control_do": "lean on preemptive currency management, deep reserves, and airtight governance to absorb outside turbulence",
        "open_do": "broadcast immediate calm, neutrality, and predictability to capture global capital fleeing regional uncertainty",
        "crunch_do": "turn external storms into safe-haven inflows by doubling down on two-way connectivity and institutional trust",
    },
}


def _build_plain_judgment(
    iso_code: str,
    traits: Any,
    event_text: str,
    parsed: Dict[str, Any],
    base_env: EnvironmentState,
    post_env: EnvironmentState,
    base_prob: float,
    post_prob: float,
    base_4d: Dict[str, float],
    post_4d: Dict[str, float],
    esi_post: float,
    eff_post: Dict[str, float],
    lang: str = "zh",
    llm_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build jargon-free, concrete, personality-driven action judgment in ZH or EN (with optional LLM narration)."""
    is_en = (lang or "zh").lower().startswith("en")
    prof = (PLAIN_PERSONA_PROFILES_EN if is_en else PLAIN_PERSONA_PROFILES).get(
        iso_code, PLAIN_PERSONA_PROFILES_EN["CHN"] if is_en else PLAIN_PERSONA_PROFILES["CHN"]
    )
    cname = prof["name"] if is_en else traits.name_zh
    nick = prof["nickname"]
    p_capped = _clamp(post_prob, 0.05, 0.95)
    b_capped = _clamp(base_prob, 0.05, 0.95)
    delta_pp = (p_capped - b_capped) * 100.0
    dt_m = round(base_env.months_to_cycle_node)

    event_domain = parsed.get("event_domain", "general")
    war_active = bool(parsed.get("war_active", False))
    direct_parties = parsed.get("direct_parties") or []
    is_direct_party = (not war_active) or (iso_code in direct_parties) or (len(direct_parties) == 0)
    lbl_zh, lbl_en = EVENT_DOMAIN_LABELS.get(event_domain, ("综合情景脉冲", "General Event"))
    domain_label = lbl_en if is_en else lbl_zh

    pb = get_domain_playbook(
        iso_code=iso_code,
        event_domain=event_domain,
        is_direct_party=is_direct_party,
        lang="en" if is_en else "zh",
        prof=prof,
        cname=cname,
    )
    nerve_hit = pb["nerve"]
    likely_actions = list(pb["do"])[:3]
    unlikely_actions = list(pb["dont"])[:2]
    headline_verdict = pb["headline"]

    if is_en:
        econ_word = "Heavy (tight margins)" if esi_post >= 0.60 else ("Moderate (tight balance)" if esi_post >= 0.45 else "Mild (comfortable room)")
        cushion_word = "Near warning floor" if post_env.real_cushion < 0.35 else ("Tight—must ration carefully" if post_env.real_cushion < 0.50 else "Relatively ample")
        nerve_word = "Wartime mobilization" if (war_active and is_direct_party) else ("High alert" if (eff_post["N_eff"] >= 0.70 or war_active) else ("Elevated vigilance" if eff_post["N_eff"] >= 0.55 else "Steady"))
        cycle_word = f"Approaching major election/congress (~{dt_m} months away, amplifying stability bias)" if dt_m <= 12 else f"~{dt_m} months to next election/congress"

        if war_active and is_direct_party:
            q_turn = "Quarters 1–2 sit at peak wartime mobilization, capital/FX controls, and deterrence signaling; only by quarters 3–4—once battlefield facts, resource burn, and outside intervention costs crystallize—do new ceasefire or settlement tracks open."
        elif war_active:
            q_turn = "Quarters 1–2 center on emergency sanctions/allied alignment and energy-shipping shock absorption; by quarters 3–4, economic inflation and supply-chain adaptation reshape how far third parties stay committed."
        elif p_capped >= 0.55:
            q_turn = "Expect the sharpest posture in quarters 1–2 to establish boundaries and deterrence; by quarters 3–4, accumulating economic costs on both sides typically reopen pragmatic bargaining windows."
        else:
            q_turn = "Expect measured, pragmatic management in the near term—watch whether fresh red-line provocations or sharper domestic strain shift the balance later."

        plain_reasons = [
            f"[Current Footing] Before this shock, {cname} faces {econ_word.lower()} economic pressure, {cushion_word.lower()} domestic buffers, and is {cycle_word.lower()}.",
            f"[Why This Personality Reacts This Way] As a '{nick}' ({prof['tagline']}), facing \"{event_text}\" ({domain_label}) shifts {cname}'s hardline posture odds from {b_capped:.0%} to {p_capped:.0%} ({delta_pp:+.0f} pts). Top move: {likely_actions[0]}",
            f"[2–4 Quarter Turning Point] {q_turn}",
        ]
        pressure_plain = [
            {"label": "Scenario Domain", "value": domain_label},
            {"label": "Economic Pressure", "value": econ_word},
            {"label": "Alert Level", "value": nerve_word},
            {"label": "Political Cycle", "value": f"~{dt_m} mo to next milestone"},
        ]
    else:
        econ_word = "偏重（手头吃紧）" if esi_post >= 0.60 else ("适中（紧平衡）" if esi_post >= 0.45 else "较轻（余粮较足）")
        cushion_word = "逼近警戒线" if post_env.real_cushion < 0.35 else ("偏紧需省着用" if post_env.real_cushion < 0.50 else "相对充裕")
        nerve_word = "最高级战时动员" if (war_active and is_direct_party) else ("高度戒备" if (eff_post["N_eff"] >= 0.70 or war_active) else ("偏敏感" if eff_post["N_eff"] >= 0.55 else "相对平稳"))
        cycle_word = f"临近重要换届/大会（约 {dt_m} 个月，求稳惯性放大）" if dt_m <= 12 else f"距下次大选/换届还有约 {dt_m} 个月"

        if war_active and is_direct_party:
            q_turn = "前 1–2 个季度处于战时动员、金融资本严控与外部防介入威慑的最高峰值期，日常和平期经济算盘暂停；要到第 3–4 季度，等战场态势定型、能源金融消耗与外部介入代价彻底明朗后，才可能出现新的停火或重构窗口。"
        elif war_active:
            q_turn = "前 1–2 个季度重点是紧急防外溢（能源航运、金融避险、盟友制裁表态与撤侨）；到第 3–4 季度，输入性通胀和供应链重构的真实账单显现后，各国站队力度会迅速向现实利益靠拢。"
        elif p_capped >= 0.55:
            q_turn = "前 1–2 个季度姿态会最硬、表态和动作都会先立住底线；到第 3–4 季度，等经济代价和对手痛感双双显现，才会重新评估是否进入务实谈条件窗口。"
        else:
            q_turn = "短期大概率维持克制与务实周旋，重点观察后续外部是否再出踩红线的突发挑衅，以及国内经济压力有没有进一步加剧。"

        plain_reasons = [
            f"【当下家底与心态】在出这件事之前，{cname}当前经济承压{econ_word}、手头余粮{cushion_word}，{cycle_word}。",
            f"【为什么按性格会这么选】{cname}属于典型的「{nick}」（{prof['tagline']}）。面对「{domain_label}」事件“{event_text}”，强硬/动员姿态概率从 {b_capped:.0%} 变为 {p_capped:.0%}（{delta_pp:+.0f} 个百分点），排在最前面的动作是：{likely_actions[0]}。",
            f"【未来 2–4 个季度的拐点】{q_turn}",
        ]
        pressure_plain = [
            {"label": "事件情景类型", "value": domain_label},
            {"label": "当下经济压力", "value": econ_word},
            {"label": "当下戒备状态", "value": nerve_word},
            {"label": "政治周期节奏", "value": f"距大选/大会约 {dt_m} 个月"},
        ]

    # Optional LLM narration enhancement (strictly preserves deterministic engine numbers!)
    narrated_by = "local_engine"
    llm_nar = llm_narrate_judgment(
        event_text=event_text,
        iso_code=iso_code,
        lang="en" if is_en else "zh",
        persona_info=prof,
        base_prob=b_capped,
        post_prob=p_capped,
        base_4d=base_4d,
        post_4d=post_4d,
        trauma_active=post_env.trauma_trigger,
        pressure_plain=pressure_plain,
        llm_cfg=llm_cfg,
    )
    if llm_nar:
        headline_verdict = llm_nar["headline_verdict"]
        nerve_hit = llm_nar["nerve_hit"]
        likely_actions = llm_nar["likely_actions"]
        unlikely_actions = llm_nar["unlikely_actions"]
        plain_reasons = llm_nar["plain_reasons"]
        narrated_by = llm_nar["narrated_by"]

    return {
        "lang": "en" if is_en else "zh",
        "country_name": cname,
        "persona_nickname": nick,
        "persona_tagline": prof["tagline"],
        "event_domain": event_domain,
        "event_domain_label": domain_label,
        "war_active": war_active,
        "is_direct_party": is_direct_party,
        "headline_verdict": headline_verdict,
        "nerve_hit": nerve_hit,
        "likely_actions": likely_actions,
        "unlikely_actions": unlikely_actions,
        "plain_reasons": plain_reasons,
        "pressure_plain": pressure_plain,
        "narrated_by": narrated_by,
    }


def _load_bible_card_meta(iso_code: str) -> Dict[str, Any]:
    try:
        raw = json.loads(_BIBLE_CARDS_PATH.read_text(encoding="utf-8"))
        for item in raw.get("nations", []):
            if item.get("iso_code") == iso_code:
                return item
    except Exception:
        pass
    return {}


def detect_country_from_text(event_text: str) -> str:
    """Detect primary target nation from free-text query; default to CHN when China-related or unspecified."""
    txt = (event_text or "").strip()
    low = txt.lower()
    # Explicitly China-centered phrasing or US-imposed tariff/chip sanctions stay CHN unless asking about US domestic policy
    if any(k in low for k in ("中国", "对华", "中美", "台海", "南海", "两会", "政治局", "人民币", "稀土", "china", "beijing", "chn")):
        return "CHN"
    if any(k in low for k in ("美国宣布", "美方宣布", "美国加征", "美方加征", "美国断供", "美方断供")) and not any(
        k in low for k in ("美国会", "美方会", "美国通胀", "美联储", "美国经济")
    ):
        return "CHN"
    rules = [
        ("RUS", ("俄罗斯", "俄乌", "普京", "莫斯科", "卢布", "russia", "moscow", "kremlin")),
        ("JPN", ("日本", "日元", "日银", "东京", "japan", "boj", "tokyo")),
        ("DEU", ("德国", "柏林", "欧元区", "德意志", "germany", "berlin")),
        ("GBR", ("英国", "英镑", "伦敦", "英格兰银行", "uk ", "britain", "london", "gbr")),
        ("IND", ("印度", "莫迪", "新德里", "卢比", "india", "modi", "delhi")),
        ("SGP", ("新加坡", "淡马锡", "新元", "singapore", "sgp")),
        ("USA", ("美国", "美联储", "白宫", "华盛顿", "特朗普", "美元", "美债", "usa", "fed ", "washington")),
    ]
    for iso, kws in rules:
        if any(k in low for k in kws):
            return iso
    return "CHN"


def _get_calibrated_chn_traits():
    traits = load_nation_card("CHN")
    traits.openness = 0.462
    traits.neuroticism = 0.648
    traits.scarcity_sensitivity = 0.585
    return traits


def _build_nation_baseline_env(iso_code: str, use_live_data: bool, months_to_cycle_node: float) -> tuple[EnvironmentState, Dict[str, Any]]:
    """Build current trusted-source baseline EnvironmentState for any of the 8 book nations."""
    if iso_code == "CHN":
        if not use_live_data:
            from simulator.data_pipeline import CHINA_RAW_MACRO_SERIES, raw_macro_to_env

            raw = CHINA_RAW_MACRO_SERIES["CHN-2025B"]
            base_env = raw_macro_to_env(raw)
            snap = {
                "mode": "cached_baseline",
                "fetched_at_utc": "offline-baseline",
                "live_sources": [],
                "raw_snapshot": asdict(raw),
                "normalized_env": asdict(base_env),
            }
        else:
            snap = fetch_live_macro_snapshot()
            base_env = EnvironmentState(**snap["normalized_env"])
        base_env.months_to_cycle_node = max(0.0, min(60.0, float(months_to_cycle_node)))
        return base_env, snap

    # Non-CHN nations: build directly from cached official 8-nation FRED + AER GPR + IMF WUI panel
    panel = load_cached_multination_panel() or {}
    qmap = (panel.get("country_panels") or {}).get(iso_code, {})
    q_cur = qmap.get("2026Q4") or qmap.get("2026Q3") or {}
    q_wui = qmap.get("2026Q3") or q_cur

    cpi = float(q_cur.get("cpi_yoy", 2.5))
    fx_dep = float(q_cur.get("fx_deprec_qoq", 0.0))
    wui = float(q_wui.get("wui", 0.40))
    gprc = q_cur.get("gprc")
    gprt = float(q_cur.get("gprt_global", 145.0))
    vix = float(q_cur.get("vix_global", 19.0))
    dt_elec = float(q_cur.get("months_to_election", months_to_cycle_node))

    misery = _clamp(0.28 + 0.045 * abs(cpi - 2.0) + 0.025 * max(0.0, fx_dep), 0.15, 0.92)
    dsr = _clamp(0.38 + 0.03 * max(0.0, cpi - 2.5) + 0.10 * _clamp(wui, 0.0, 1.5), 0.20, 0.88)
    fiscal = _clamp(0.38 + 0.03 * max(0.0, cpi - 2.0) + 0.02 * max(0.0, fx_dep), 0.20, 0.88)
    asset = _clamp(0.30 + 0.015 * max(0.0, vix - 15.0) + 0.12 * _clamp(wui, 0.0, 1.5), 0.18, 0.88)
    ext_shock = _clamp(0.28 + (0.14 * min(3.5, float(gprc)) if gprc is not None else 0.12) + 0.0012 * max(0.0, gprt - 100.0), 0.15, 0.88)
    real_cushion = _clamp(0.76 - 0.55 * compute_esi(misery, dsr, fiscal, asset), 0.22, 0.85)
    gfc = _clamp(0.32 + 0.02 * max(0.0, vix - 14.0) + 0.03 * max(0.0, fx_dep), 0.20, 0.85)

    base_env = EnvironmentState(
        external_shock=round(ext_shock, 4),
        proxy_stress=round(_clamp(0.55 * misery + 0.45 * fiscal, 0.15, 0.92), 4),
        months_to_cycle_node=max(0.0, min(60.0, dt_elec)),
        trauma_trigger=False,
        misery_index=round(misery, 4),
        debt_service_ratio=round(dsr, 4),
        fiscal_tightness=round(fiscal, 4),
        asset_wealth_drag=round(asset, 4),
        real_cushion=round(real_cushion, 4),
        rival_power_ratio=0.72,
        rival_pain=0.45,
        global_liquidity_squeeze=round(gfc, 4),
    )
    srcs = [
        f"FRED {iso_code} CPI ({cpi:+.1f}%)",
        f"IMF/Stanford WUI ({wui:.2f})",
        f"下次大选/换届倒计时 ({dt_elec:.0f}月)",
    ]
    if gprc is not None:
        srcs.insert(0, f"AER 国别地缘风险 GPRC ({float(gprc):.2f})")
    snap = {
        "mode": "live_multination_panel",
        "fetched_at_utc": panel.get("fetched_at_utc", "cached"),
        "live_sources": srcs,
        "raw_snapshot": q_cur,
        "normalized_env": asdict(base_env),
    }
    return base_env, snap


def _build_personality_reasoning(
    traits: Any,
    card_meta: Dict[str, Any],
    event_text: str,
    parsed: Dict[str, Any],
    base_env: EnvironmentState,
    post_env: EnvironmentState,
    base_prob: float,
    post_prob: float,
    base_4d: Dict[str, float],
    post_4d: Dict[str, float],
    bd_post: Dict[str, float],
    eff_post: Dict[str, float],
    out_sig: float,
    in_ext: float,
) -> List[str]:
    """Generate clear Chinese psychological & institutional reasoning from the nation's personality card."""
    reasons: List[str] = []
    esi = bd_post["esi"]
    hijack = bd_post.get("hijack_intensity", 0.0)
    cname = traits.name_zh
    mbti = traits.mbti_type
    archetype = card_meta.get("archetype_zh") or f"{mbti} 国家原型"

    # 1. Baseline economic mood & effective personality
    if esi > 0.58:
        o_phrase = (
            f"但因真实缓冲垫已逼近低位（{post_env.real_cushion:.2f}），反而倒逼出务实松绑弹性，表观开放度升至 O_eff={eff_post['O_eff']:.2f}"
            if eff_post["O_eff"] >= traits.openness
            else f"试错开放弹性同步压缩至 O_eff={eff_post['O_eff']:.2f}"
        )
        mood_desc = (
            f"当前{cname}（{mbti} · {archetype}）宏观经济压力偏紧（ESI={esi:.2f} > 0.45 参照点），"
            f"受前景理论“损失厌恶”影响，表观危机敏感度已从基线 {traits.neuroticism:.2f} 上浮至 N_eff={eff_post['N_eff']:.2f}；{o_phrase}。"
        )
    elif esi < 0.40:
        mood_desc = f"当前{cname}（{mbti} · {archetype}）经济压力温和（ESI={esi:.2f}），手头余粮相对宽裕，心态更从容（N_eff={eff_post['N_eff']:.2f}, O_eff={eff_post['O_eff']:.2f}）。"
    else:
        mood_desc = f"当前{cname}（{mbti} · {archetype}）处于紧平衡区间（ESI={esi:.2f}），按标准的 {mbti} 性格基线运行（O={traits.openness:.2f}, C={traits.conscientiousness:.2f}, N={traits.neuroticism:.2f}）。"
    reasons.append(f"【当下心理起跑线】{mood_desc}")

    # 2. Specific nerve triggered by the Black Swan / Event
    if post_env.trauma_trigger:
        redlines = "、".join((card_meta.get("trauma_red_lines") or [])[:2])
        rl_note = f"（核心创伤红线：{redlines}）" if redlines else ""
        reasons.append(
            f"【触发创伤红线与理智熔断（熔断强度 {hijack:.2f}）】事件“{event_text}”直接命中{cname}的安全或核心底线禁忌{rl_note}。"
            f"依据创伤翻转与注意力劫持机制，{mbti} 体系会压缩短期商业 ROI 算账，把资源优先集中到防线与自主替代上："
            f"产业/资源动员从 {base_4d['industrial_mobilization']:.2f} 跃升至 {post_4d['industrial_mobilization']:.2f}，"
            f"对外强硬反制从 {base_4d['external_counterstrike']:.2f} 跃升至 {post_4d['external_counterstrike']:.2f}，"
            f"务实开放意愿则收紧至 {post_4d['tactical_openness']:.2f}。"
        )
    elif parsed["delta_truce_window"] > 0.15:
        reasons.append(
            f"【外部台阶触发务实算账窗口】事件释出了明显缓和/谈判窗口（+{parsed['delta_truce_window']:.2f}）。"
            f"在未触碰底线的前提下，{cname}（{mbti}）优先锁定确定性收益，务实开放/合作倾向从 {base_4d['tactical_openness']:.2f} 升至 {post_4d['tactical_openness']:.2f}，"
            f"强硬对抗概率回落至 {post_prob:.1%}。"
        )
    elif post_env.real_cushion < 0.34:
        reasons.append(
            f"【内部缓冲垫逼近底线引发“危机倒逼松绑”】叠加该事件冲击后，真实缓冲垫降至 {post_env.real_cushion:.2f}（低于 0.34 临界线）。"
            f"过度刚性压制会进一步抽干现金流，系统反而会克制单纯高压管控（{post_4d['domestic_control']:.2f}），"
            f"转而抬升务实开放与稳盘托底意愿（{post_4d['tactical_openness']:.2f}）。"
        )
    else:
        diversion = card_meta.get("stress_diversion_preference") or ""
        div_note = f"结合其压力转嫁偏好（{diversion}），" if diversion else ""
        reasons.append(
            f"【性格基线与多维压力均衡】事件未直接击穿核心红线，但改变了外部与内部压力配比。"
            f"{div_note}系统对外信号强度={out_sig:.2f}、对内秩序管控={post_4d['domestic_control']:.2f}、务实开放度={post_4d['tactical_openness']:.2f}。"
        )

    # 3. Overall stance delta summary
    delta_p = post_prob - base_prob
    direction = "偏向强硬管控 / 动员反制" if post_prob >= 0.5 else "偏向务实开放 / 阶段缓和"
    reasons.append(
        f"【综合决策结论】事件落地后，模型预测{cname}总体响应姿态由强硬概率 {base_prob:.1%} 变为 {post_prob:.1%}（净变动 {delta_p:+.1%}），"
        f"整体判断为「{direction}」。建议继续跟踪事件后 2–4 个季度的通胀/汇率与外部摩擦反馈。"
    )
    return reasons


def predict_black_swan_reaction(
    event_text: str,
    use_live_data: bool = True,
    months_to_cycle_node: float = 16.0,
    iso_code: str = "CHN",
    lang: str = "zh",
    llm_config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Predict immediate 4D reaction, 8-quarter cascade, and personality explanation in ZH or EN (optional LLM enhancement)."""
    req_iso = (iso_code or "CHN").strip().upper()
    llm_parsed = llm_parse_event(event_text, req_iso, llm_cfg=llm_config) if use_live_data else None

    if req_iso == "AUTO":
        resolved_iso = llm_parsed["iso_code"] if llm_parsed else detect_country_from_text(event_text)
    elif req_iso in EIGHT_NATIONS:
        resolved_iso = req_iso
    else:
        resolved_iso = "CHN"

    traits = _get_calibrated_chn_traits() if resolved_iso == "CHN" else load_nation_card(resolved_iso)
    card_meta = _load_bible_card_meta(resolved_iso)
    base_env, snapshot_info = _build_nation_baseline_env(resolved_iso, use_live_data, months_to_cycle_node)
    parsed = llm_parsed if llm_parsed else parse_event_text_to_shock(event_text)
    parsed.setdefault("parsed_by", "local_rules")
    # Ensure rule-level domain / war detection always enriches LLM parses cleanly
    rule_meta = parse_event_text_to_shock(event_text)
    for _k in ("event_domain", "event_domain_label_zh", "event_domain_label_en", "war_active", "direct_parties"):
        parsed.setdefault(_k, rule_meta[_k])
    if rule_meta["war_active"]:
        parsed["war_active"] = True
        parsed["event_domain"] = "kinetic_war"
        parsed["event_domain_label_zh"] = rule_meta["event_domain_label_zh"]
        parsed["event_domain_label_en"] = rule_meta["event_domain_label_en"]
        parsed["trauma_trigger"] = True

    war_active = bool(parsed.get("war_active", False))
    direct_parties = parsed.get("direct_parties") or []
    is_direct_party = (not war_active) or (resolved_iso in direct_parties) or (len(direct_parties) == 0)

    # Apply parsed black-swan event onto current baseline EnvironmentState
    post_env = EnvironmentState(**base_env.__dict__)
    ext_scale = 1.0 if is_direct_party else (0.72 if resolved_iso in ("USA", "JPN") else (0.45 if resolved_iso == "SGP" else 0.58))
    post_env.external_shock = round(max(0.05, min(1.0, base_env.external_shock + parsed["delta_external_shock"] * ext_scale)), 4)
    post_env.rival_pain = round(max(0.05, min(1.0, base_env.rival_pain + parsed["delta_truce_window"])), 4)
    post_env.global_liquidity_squeeze = round(max(0.10, min(1.0, base_env.global_liquidity_squeeze + parsed["delta_gfc"])), 4)
    dom_shift = parsed["domestic_stress_shock"] / 100.0
    post_env.misery_index = round(max(0.10, min(0.98, base_env.misery_index + 0.65 * dom_shift)), 4)
    post_env.proxy_stress = round(max(0.15, min(0.98, base_env.proxy_stress + 0.70 * dom_shift)), 4)
    post_env.real_cushion = round(max(0.16, min(0.88, base_env.real_cushion - 0.55 * dom_shift - 0.25 * max(0.0, parsed["delta_external_shock"]))), 4)
    # Trauma red line triggers directly for non-war target events, war belligerents, or frontline war stakeholders
    if war_active:
        post_env.trauma_trigger = bool(is_direct_party or resolved_iso in ("USA", "JPN"))
        if is_direct_party:
            post_env.external_shock = 1.0
    else:
        post_env.trauma_trigger = bool(base_env.trauma_trigger or parsed["trauma_trigger"])

    active_theories = {"v1_base_ocean", "v2_econ_scarcity_signaling", "v3_rival_asymmetry", "v4_global_financial_cycle"}
    base_prob, base_4d, _ = predict_multidimensional_response(
        traits, base_env, active_theories=active_theories, use_dynamic_hijack=True
    )

    # Amygdala Hijack fix: when a core trauma red line or hot war is active, suppress peacetime
    # Drazen-Grilli consumer-stimulus softening so low cash cushions never cancel wartime survival posture.
    eval_env = EnvironmentState(**post_env.__dict__)
    if eval_env.trauma_trigger:
        eval_env.real_cushion = max(0.40, base_env.real_cushion)

    post_prob, post_4d, bd_post = predict_multidimensional_response(
        traits, eval_env, active_theories=active_theories, use_dynamic_hijack=True
    )

    # Calibrated Wartime / Red-Line Survival Hijack bounds (prevents negative-logit attenuation)
    if war_active and is_direct_party:
        post_prob = max(
            post_prob,
            _clamp(0.84 + 0.09 * traits.neuroticism + 0.04 * (1.0 - traits.openness) - 0.04 * traits.agreeableness, 0.85, 0.95),
        )
        post_4d = {
            "domestic_control": round(max(post_4d["domestic_control"], _clamp(0.76 + 0.20 * traits.conscientiousness, 0.82, 0.96)), 4),
            "industrial_mobilization": round(max(post_4d["industrial_mobilization"], _clamp(0.80 + 0.14 * traits.conscientiousness, 0.84, 0.96)), 4),
            "external_counterstrike": round(max(post_4d["external_counterstrike"], _clamp(0.84 + 0.10 * traits.neuroticism, 0.86, 0.96)), 4),
            "tactical_openness": round(min(post_4d["tactical_openness"], _clamp(0.08 + 0.10 * traits.openness, 0.06, 0.18)), 4),
        }
        bd_post["hijack_intensity"] = round(max(float(bd_post.get("hijack_intensity", 0.0)), 0.92), 4)
    elif war_active and not is_direct_party:
        if resolved_iso == "SGP":
            # Survival CEO reacts to regional war with neutral safe-haven vigilance, NOT belligerence
            post_prob = _clamp(min(post_prob, 0.46), 0.36, 0.48)
            post_4d = {
                "domestic_control": round(max(post_4d["domestic_control"], 0.74), 4),
                "industrial_mobilization": round(_clamp(post_4d["industrial_mobilization"], 0.45, 0.65), 4),
                "external_counterstrike": round(min(post_4d["external_counterstrike"], 0.30), 4),
                "tactical_openness": round(max(post_4d["tactical_openness"], 0.62), 4),
            }
        elif resolved_iso in ("USA", "JPN"):
            floor_p = 0.76 if resolved_iso == "USA" else 0.70
            ceil_p = 0.84 if resolved_iso == "USA" else 0.78
            post_prob = _clamp(max(post_prob, floor_p), floor_p, ceil_p)
            post_4d = {
                "domestic_control": round(_clamp(max(post_4d["domestic_control"], 0.62), 0.62, 0.78), 4),
                "industrial_mobilization": round(_clamp(max(post_4d["industrial_mobilization"], 0.68), 0.68, 0.82), 4),
                "external_counterstrike": round(_clamp(max(post_4d["external_counterstrike"], 0.76 if resolved_iso == "USA" else 0.62), 0.62, 0.84 if resolved_iso == "USA" else 0.72), 4),
                "tactical_openness": round(_clamp(min(post_4d["tactical_openness"], 0.28), 0.16, 0.30), 4),
            }
            bd_post["hijack_intensity"] = round(max(float(bd_post.get("hijack_intensity", 0.0)), 0.68), 4)
    elif post_env.trauma_trigger and is_direct_party:
        # Non-war core red-line breach (sovereignty crisis or full chip blockade) must decisively exceed neutral
        post_prob = max(post_prob, _clamp(0.60 + 0.14 * traits.neuroticism, 0.62, 0.78))
        post_4d = {
            **post_4d,
            "external_counterstrike": round(max(post_4d["external_counterstrike"], 0.66), 4),
            "industrial_mobilization": round(max(post_4d["industrial_mobilization"], 0.66), 4),
            "tactical_openness": round(min(post_4d["tactical_openness"], 0.36), 4),
        }
        bd_post["hijack_intensity"] = round(max(float(bd_post.get("hijack_intensity", 0.0)), 0.55), 4)

    esi_post = compute_esi(
        post_env.misery_index,
        post_env.debt_service_ratio,
        post_env.fiscal_tightness,
        post_env.asset_wealth_drag,
    )
    eff_post = compute_effective_ocean(traits, esi_post, post_env.real_cushion)
    out_sig, in_ext = compute_asymmetric_extraction_signaling(
        traits, esi_post, post_env.real_cushion, post_env.trauma_trigger
    )

    reasoning = _build_personality_reasoning(
        traits,
        card_meta,
        event_text,
        parsed,
        base_env,
        post_env,
        base_prob,
        post_prob,
        base_4d,
        post_4d,
        bd_post,
        eff_post,
        out_sig,
        in_ext,
    )
    plain_judgment = _build_plain_judgment(
        resolved_iso,
        traits,
        event_text,
        parsed,
        base_env,
        post_env,
        base_prob,
        post_prob,
        base_4d,
        post_4d,
        esi_post,
        eff_post,
        lang=lang,
        llm_cfg=llm_config if use_live_data else None,
    )

    # Also project 8 quarters forward via closed-loop engine
    dyn0 = DynamicEnvironment(
        quarter_idx=0,
        label="当下起跑",
        external_pressure=base_env.external_shock,
        external_demand=0.52,
        proxy_stress=base_env.proxy_stress,
        counterpart_pain=base_env.rival_pain,
        months_to_cycle_node=base_env.months_to_cycle_node,
        trauma_active=False,
        economic_stress_index=compute_esi(
            base_env.misery_index,
            base_env.debt_service_ratio,
            base_env.fiscal_tightness,
            base_env.asset_wealth_drag,
        ),
        real_cushion=max(0.36, base_env.real_cushion + 0.16),
        face_narrative_score=round(68.0 + 11.0 * traits.status_signaling_bias, 1),
    )
    shocks = compile_fine_grained_shocks(
        FineGrainedShock(
            tariff_shock=parsed["tariff_shock"],
            tech_embargo=parsed["tech_embargo"],
            geopolitical_friction=parsed["geopolitical_friction"] * (1.0 if is_direct_party else 0.65),
            global_demand_shift=parsed["global_demand_shift"],
            domestic_stress_shock=parsed["domestic_stress_shock"],
            start_quarter=1,
            duration_quarters=4 if (war_active and is_direct_party) else 2,
        )
    )
    cascade_recs, _ = run_china_closed_loop(traits, dyn0, num_quarters=8, shocks=shocks)

    return {
        "event_text": event_text,
        "nation_profile": {
            "iso_code": resolved_iso,
            "name_zh": traits.name_zh,
            "mbti": traits.mbti_type,
            "archetype_zh": card_meta.get("archetype_zh", f"{traits.mbti_type} 原型"),
            "ocean": {
                "O": round(traits.openness, 2),
                "C": round(traits.conscientiousness, 2),
                "E": round(traits.extraversion, 2),
                "A": round(traits.agreeableness, 2),
                "N": round(traits.neuroticism, 2),
            },
            "months_to_cycle_node": round(base_env.months_to_cycle_node, 1),
        },
        "data_feed_status": {
            "mode": snapshot_info["mode"],
            "fetched_at_utc": snapshot_info["fetched_at_utc"],
            "live_sources": snapshot_info.get("live_sources", []),
        },
        "parsed_shock": parsed,
        "baseline_prediction": {
            "hardline_probability": round(_clamp(base_prob, 0.05, 0.95), 4),
            "action_4d": base_4d,
        },
        "post_event_prediction": {
            "hardline_probability": round(_clamp(post_prob, 0.05, 0.95), 4),
            "stance_label": "强硬管控 / 动员反制为主" if post_prob >= 0.5 else "务实开放 / 阶段缓和为主",
            "action_4d": post_4d,
            "esi": esi_post,
            "real_cushion": post_env.real_cushion,
            "trauma_active": post_env.trauma_trigger,
            "hijack_intensity": bd_post.get("hijack_intensity", 0.0),
            "effective_ocean": eff_post,
        },
        "personality_reasoning": reasoning,
        "plain_judgment": plain_judgment,
        "forward_8q_cascade": [
            {
                "label": r.label,
                "external_pressure": r.env_before.external_pressure,
                "counterpart_pain": r.env_before.counterpart_pain,
                "esi": r.economic_stress_index,
                "real_cushion": r.real_cushion,
                "action": asdict(r.action),
                "attribution_layer": r.attribution_layer,
            }
            for r in cascade_recs
        ],
    }
