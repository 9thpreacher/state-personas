"""8-Nation × 7-Domain Bilingual (ZH/EN) Action Playbooks for Jargon-Free Event Forecasting.

Ensures every free-text event (active kinetic war, geopolitical deterrence, trade/tech
sanctions, financial/macro shocks, domestic crisis, de-escalation, or general events)
produces strictly domain-coherent, personality-faithful actions — never pasting trade
tariff templates onto military conflicts or consumer-stimulus lines onto active wars.
"""

from __future__ import annotations

from typing import Any, Dict, List


# Format per nation -> domain -> {do: [...], dont: [...], headline_prefix: str, nerve: str}
# Domains:
#   kinetic_war_direct    : Direct belligerent / core sovereignty hot war
#   kinetic_war_spillover : Major war elsewhere impacting this nation as stakeholder/bystander
#   geopolitical_tension  : Drills, blockades, border/sea standoffs (short of full shooting war)
#   trade_tech            : Tariffs, chip bans, sanctions, supply-chain restrictions
#   financial_macro       : Rate hikes/cuts, currency swings, oil/inflation, bond shocks
#   domestic_crisis       : Unemployment, deflation, debt default, fiscal/political turmoil
#   deescalation          : Truce, tariff rollback, ceasefire, diplomatic thaw
#   general               : Unclassified general event (honest personality-baseline response)

DOMAIN_PLAYBOOKS_ZH: Dict[str, Dict[str, Dict[str, Any]]] = {
    "CHN": {
        "kinetic_war_direct": {
            "nerve": "🚨 已彻底击穿中国（保守严父型）最高级死穴——核心主权领土爆发直接武装冲突。按这个性格，日常商业盈亏、外贸增长和“促消费”会瞬间全部让位，系统切入“不惜代价掌控局面、先拿结果再算经济账”的战时最高动员模式。",
            "do": [
                "立即切入战时/准战时最高指挥与战略资源动员，全力争取速战可控结果，同时严防战事拖成失控的长期全面消耗战",
                "对内第一时间启动金融稳定、资本外汇管制、能源粮食储备调度与全维度舆论稳盘，绝不允许内部出现挤兑或社会踩踏",
                "针对第三方军事介入或极端金融冻结，亮出高烈度威慑与不对称反制底牌，迫使外部势力审慎评估直接下场的代价",
            ],
            "dont": [
                "绝不会在核心主权或安全底线目标未落地前，为了短期股市、汇率或外贸账面好看而中途服软停手",
                "绝不会在战时放任资本自由外逃或放松国内秩序与供应链管控",
            ],
            "headline": "战时最高动员：中国（保守严父型）大概率立刻暂停日常经济算盘，全力统筹军事可控推进、对内金融资本严控与防外部介入威慑。",
        },
        "kinetic_war_spillover": {
            "nerve": "⚠️ 外部爆发高烈度热战，立刻拉响中国（保守严父型）的能源、航运与地缘外溢警报。它最怕外部乱局传导成自家供应链和金融风险，第一反应是“稳边、囤粮、绝不轻易被拖下水”。",
            "do": [
                "迅速启动海外撤侨、能源与大宗商品战略备份，紧盯海上航道与跨境结算风险",
                "外交上保持克制中立与劝和促谈姿态，绝不主动卷入非核心主权的外部热战泥潭",
                "对内防范输入性油价/通胀和金融市场剧烈波动，先保住国内经济基本盘不失速",
            ],
            "dont": [
                "大概率不会为了第三方阵营情绪而直接出兵介入非核心利益战区",
                "不会放任全球恐慌情绪无缓冲地冲击国内汇率和关键物资供给",
            ],
            "headline": "防外溢稳盘：中国（保守严父型）大概率迅速排查能源航运与金融外溢风险，外交劝和避战、绝不轻易被拖入外部热战。",
        },
        "geopolitical_tension": {
            "nerve": "⚠️ 外部动作逼近中国（保守严父型）的主权与安全红线。按这种性格，虽极度厌恶不可控的消耗战，但绝不允许外部误判底线，因此会先用高可见度威慑立住规矩。",
            "do": [
                "迅速升级高规格军演、常态化巡航与强硬外交表态，用看得见的威慑划清红线、防止对手误判",
                "同步做好海空通道、金融与关键供应链的极端推演和应急预案，做到“备战而不轻战”",
                "对内收紧安全与舆论风控，确保社会预期稳定、不出现盲目恐慌",
            ],
            "dont": [
                "不会为了安抚短期市场情绪而在主权和核心安全立场上做模糊退让",
                "在底线尚未被彻底踩穿前，也不会主动把可控摩擦推向失控的全面热战",
            ],
            "headline": "红线立威：中国（保守严父型）大概率升级军演威慑与强硬外交划界，做到备战可控，同时严防局势被外部误判推向失控。",
        },
        "trade_tech": {
            "nerve": "⚠️ 戳中中国（保守严父型）的核心科技与经贸反卡脖子红线。平时最重确定性现金流，但一旦被单边极限施压或断供，绝不肯低头示弱，会转向精准反制加自主替代。",
            "do": [
                "立刻对外精准对等反制（如对等关税、关键矿产/稀土出口管制或定向供应链卡点回击），绝不让施压方零代价得分",
                "集中财政与产业资源强推核心芯片、算力与关键环节的国产自主替代",
                "对内加码稳外贸、开拓非美市场并稳住金融汇率底盘，防止外部冲击引发内部就业踩踏",
            ],
            "dont": [
                "短期内绝不会主动服软让步，或交出核心产业升级权去换取暂时息事宁人",
                "也不会一刀切式自我闭关，仍会暗中护住关键外贸订单与可争取的海外市场",
            ],
            "headline": "精准反制 + 自主替代：中国（保守严父型）大概率对等回击关键供应链卡点，同时集中资源强推国产替代并稳住外贸底盘。",
        },
        "financial_macro": {
            "nerve": "🟠 这件事主要通过汇率、利率或输入性通胀冲击中国（保守严父型）最看重的“金融防线与可控感”。它极度厌恶汇率失控与资金无序外流。",
            "do": [
                "果断动用央行逆周期调节、离岸流动性工具与跨境资本宏观审慎管理，死守汇率不发生单边踩踏",
                "货币政策保持“以我为主”的温和节奏，避免为了硬跟外部利率而误伤国内实体经济",
                "重点排查地方债、中小金融机构与大宗商品输入成本风险，守住不发生系统性金融风险底线",
            ],
            "dont": [
                "不会放任汇率自由暴贬引发资本无序外逃",
                "也不会搞无节制大水漫灌，牺牲长期金融纪律去换短期喘息",
            ],
            "headline": "死守金融防线：中国（保守严父型）大概率启动央行稳汇率与跨境风控工具，以我为主温和调节，严防输入性波动演变为系统风险。",
        },
        "domestic_crisis": {
            "nerve": "🟠 直接打在中国（保守严父型）的内部承压痛点（就业、债务或预期下滑）上。这种性格最怕的不是增速慢一点，而是“家底失血引发系统失序”，因此会迅速切入务实托底模式。",
            "do": [
                "加码中央财政化债、特别国债与定向促消费/稳就业托底政策，先把经济基本盘托住",
                "在底线可控前提下给民企和重点行业务实松绑，优先稳住社会信心与现金流",
                "外交上更倾向避免无谓的新增外部冲突，集中精力先解决内部痛点",
            ],
            "dont": [
                "不会在内部承压吃紧时主动对外挑起高成本消耗战",
                "也不会放任地方债务或房地产风险无序出清引发连锁挤兑",
            ],
            "headline": "内稳托底优先：中国（保守严父型）大概率加码财政化债与定向稳就业托底，务实松绑现金流，同时尽量避免外部新增消耗。",
        },
        "deescalation": {
            "nerve": "✅ 未触碰任何核心红线，反而出现了明确的务实台阶。按中国（保守严父型）的脾气，只要面子和底线安全，会立刻切回实用主义算大账，抓住窗口锁定确定性收益。",
            "do": [
                "顺势接住台阶开展务实对话、阶段性降税或扩大免签与市场准入，先把外贸订单和外资信心稳住",
                "借外部缓和窗口把主要精力转回国内产业升级、化债与稳增长",
                "表面保持不卑不亢的平等姿态，同时在细节里落实可兑现的商业合作",
            ],
            "dont": [
                "不会放着现成的缓和台阶不接、刻意把摩擦继续扩大化",
                "也不会因为短期缓和就彻底放弃核心科技自主备份和长期安全底线",
            ],
            "headline": "务实接招稳盘：中国（保守严父型）大概率顺势锁定经贸缓和红利，稳住外贸与外资现金流，同时把重心转回国内经济修复。",
        },
        "general": {
            "nerve": "🔵 这件事未直接命中战争、制裁或金融危机等明确死穴。按中国（保守严父型）的日常底色，它会先评估是否威胁内部秩序与长期可控感，再做稳健务实应对。",
            "do": [
                "先通过官方渠道评估实际影响半径，保持稳健克制、不急于情绪化表态",
                "优先守住国内秩序、经济平稳运行与长期规划节奏，按既定步调微调应对",
            ],
            "dont": [
                "在未触及核心底线前，不会轻易做出打破常规的激进豪赌",
                "不会放任事态未经风控评估就自由发酵失控",
            ],
            "headline": "稳健评估应对：中国（保守严父型）大概率保持克制与可控节奏，先评估对内部稳盘与底线的实际影响再做务实微调。",
        },
    },
    "USA": {
        "kinetic_war_direct": {
            "nerve": "🚨 直接触及美国（掀桌创业狂型）的军事安全与霸权威信核心。一旦直接开火，白宫和五角大楼会迅速拉满海空军力、金融美元武器化与盟友联动，同时死盯国内伤亡与油价选票痛点。",
            "do": [
                "立刻动用全球投送军力、情报监视与前沿部署压制态势，把军事与金融筹码一次性拉到最高",
                "联合盟友祭出极限美元清算冻结、能源与高科技全面禁运，切断对手外部融资与补给线",
                "国内同步启动战略石油储备与通胀压制预案，严防战事推高油价和股市崩盘反噬选情",
            ],
            "dont": [
                "短期内不会轻易示弱退场，避免背上“霸权退缩”的国内政治污名",
                "在没有明确可包装成“胜利”的条件前，不会无条件解除金融与技术制裁",
            ],
            "headline": "极限军政金融联动：美国（掀桌创业狂型）大概率迅速拉满前沿军力部署、盟友联合与美元金融制裁，同时紧盯油价与选情承受力。",
        },
        "kinetic_war_spillover": {
            "nerve": "🚨 关键战略区爆发热战，直接撞上美国（掀桌创业狂型）的同盟信誉、芯片供应链与选民反战通胀情绪的激烈撕扯——对外声势必须拉满，但对直接全面卷入核大国热战会极其精算。",
            "do": [
                "第一时间高调宣布极限金融制裁、出口全面禁运与军援/情报支援，拉拢印太或欧洲盟友集体施压",
                "在战区外围加强海空威慑和航道护航，同时反复精算美军直接大规模下场的伤亡与升级风险",
                "紧急启动芯片供应链避险、战略物资储备与稳市场喊话，防止通胀和美股暴跌引爆国内政治反噬",
            ],
            "dont": [
                "不会在舆论和制裁表态上保持沉默或置身事外",
                "在未评估清楚核升级和通胀代价前，也不会毫无保留地一键投入无上限地面消耗战",
            ],
            "headline": "高调制裁威慑 + 精算下场代价：美国（掀桌创业狂型）大概率立刻拉满联盟制裁、军援与外围威慑，同时死盯通胀股市与升级风险。",
        },
        "geopolitical_tension": {
            "nerve": "⚠️ 外部安全摩擦触发美国（掀桌创业狂型）的“霸权威慑本能”。习惯先高调亮肌肉、拉盟友联合施压，把威慑筹码抬高再迫使对手退让。",
            "do": [
                "高调增加前沿军演、舰机巡航与盟友联合声明，公开划定威慑姿态",
                "同步抛出定向制裁清单或军售加码，用高频筹码测试对手反应",
            ],
            "dont": [
                "不会在对手高调施压时主动单方面撤回前沿存在",
                "也不会放任盟友信心动摇而不做公开安抚",
            ],
            "headline": "高调威慑加码：美国（掀桌创业狂型）大概率联动盟友强化前沿军事存在与定向制裁威慑，先占舆论和筹码上风。",
        },
        "trade_tech": {
            "nerve": "⚠️ 经贸科技博弈正是美国（掀桌创业狂型）最顺手的主场——习惯先掀桌把关税和制裁价码拉满，逼对手坐回谈判桌重签规则。",
            "do": [
                "高调祭出关税加码、出口管制清单与实体制裁，先把谈判筹码和国内声势拉满",
                "施压盟友配合统一科技封锁口径，防止关键芯片和设备通过第三方绕道",
                "紧盯美股与核心通胀指标，一旦反制伤及自家消费和科技巨头，会迅速留出豁免或交易窗口",
            ],
            "dont": [
                "不会在对方刚反击时立刻认输撤回关税大棒",
                "也不会无视华尔街暴跌或通胀反弹而永远拒绝包装一场“胜利交易”",
            ],
            "headline": "先掀桌抬价码：美国（掀桌创业狂型）大概率加码关税与科技清单施压，同时盯着通胀和美股脸色寻找有利可图的交易点。",
        },
        "financial_macro": {
            "nerve": "🟠 直接打在美国（掀桌创业狂型）最敏感的选票命门——通胀、油价、利率和股市上。经济痛点一旦传导到选民账单，白宫的耐心会迅速缩短。",
            "do": [
                "美联储与财政部紧盯通胀与美债利率，偏鹰遏制物价或紧急干预流动性防债市失稳",
                "白宫迅速动用释放战储、施压产油国或调整部分关税豁免来压低民众生活成本",
                "对外高成本对抗的耐心明显缩短，更急着拿出能稳住市场和选票的短期成果",
            ],
            "dont": [
                "不会在通胀失控和股市大跌时继续加码推高物价的盲目对抗",
                "不会坐视美元信用或美债流动性出现系统性裂痕而不救市",
            ],
            "headline": "紧盯通胀与选票痛点：美国（掀桌创业狂型）大概率优先压物价、稳债市股市，对外耗钱对抗的耐心会明显缩短。",
        },
        "domestic_crisis": {
            "nerve": "🟠 国内经济或政治压力激化，会放大美国（掀桌创业狂型）的党派极化与“对外甩锅转移矛盾”冲动，同时迫使白宫急于推出立竿见影的短期政绩。",
            "do": [
                "在国会与行政令之间强推减税、财政刺激或产业回流法案，先把选民和资本市场安抚住",
                "对外言辞往往更趋强硬，借外部议题凝聚国内选票注意力",
            ],
            "dont": [
                "不会在内部焦虑高企时做出容易被对手攻击为“对外软弱”的公开妥协",
                "不会放任美股和就业数据持续恶化而不动用货币/财政工具兜底",
            ],
            "headline": "内救市 + 外转嫁：美国（掀桌创业狂型）大概率密集出牌稳股市就业，同时借强硬对外表态转移国内党派压力。",
        },
        "deescalation": {
            "nerve": "✅ 外部出现可谈条件，正好契合美国（掀桌创业狂型）“见好就收、包装成大胜协议”的交易本能。",
            "do": [
                "高调宣布达成阶段性协议并放大自身赢得的筹码，顺势给股市和通胀松绑",
                "保留随时重启关税或制裁的“回弹条款”，维持后续继续要价的主动权",
            ],
            "dont": [
                "不会彻底放弃核心科技领先优势与长期遏制工具箱",
                "不会在能收割短期市场红利时故意把谈判桌掀翻",
            ],
            "headline": "见好就收签交易：美国（掀桌创业狂型）大概率把缓和包装成“重大胜利协议”，顺势稳通胀提股市，同时保留回弹筹码。",
        },
        "general": {
            "nerve": "🔵 未直接触发核心红线，美国（掀桌创业狂型）会按惯常的“高调表态、测试筹码、盯着市场与选票反馈”节奏灵活出牌。",
            "do": [
                "先高调释放政策风声测试各方与华尔街反应，再动态调整实际落地力度",
                "兼顾霸权议程与国内选情收益，有利就推进、遇市场强烈反弹就迅速转向",
            ],
            "dont": [
                "不会拘泥于一成不变的旧规矩，随时愿意重定规则抢主动权",
            ],
            "headline": "试探筹码灵活出牌：美国（掀桌创业狂型）大概率先放风试探各方与市场反应，再按选票与利益收益动态定调。",
        },
    },
    "RUS": {
        "kinetic_war_direct": {
            "nerve": "🚨 直接踩爆俄罗斯（偏执硬汉型）刻在骨子里的生存与安全缓冲区创伤。按这种性格，GDP 暴跌和制裁从来不是停手理由，只会进一步激发“宁可吃苦绝不退半步”的战时死扛本能。",
            "do": [
                "全力切入战时经济与军工总动员，把国内财政、能源收入和人力优先倾注到前线与安全防线",
                "对内全面收紧资本、卢布与社会管控，承受高通胀与消费压缩以换取持久战能力",
                "高调亮出战略核威慑与不对称反制（能源/粮食/影子航运），全力向东向南打通替代贸易生命线",
            ],
            "dont": [
                "绝不会因为西方制裁升级、卢布贬值或经济阵痛而在核心安全底线上单方面撤退",
                "绝不会轻信外部口头安全承诺而主动交出已有战场筹码",
            ],
            "headline": "战时死扛到底：俄罗斯（偏执硬汉型）大概率全面拉满军工动员与战略威慑，宁扛高通胀阵痛绝不在安全底线上退让。",
        },
        "kinetic_war_spillover": {
            "nerve": "🟠 他国爆发重大热战，俄罗斯（偏执硬汉型）第一反应是从冷酷地缘安全与资源筹码视角出发：西方注意力和军工产能被牵制，正是扩大自身筹码与深化东向合作的窗口。",
            "do": [
                "借西方战略资源被分散的窗口，巩固自身安全方向筹码并强化能源/军工自主循环",
                "加密与非西方关键伙伴的能源、粮食与本币结算合作，趁油价波动对冲国内财政压力",
                "同步提升本国战略戒备，防止全球冲突外溢冲击自家周边安全缓冲",
            ],
            "dont": [
                "不会跟着西方阵营站队或配合单边制裁",
                "不会放松自身战备与能源绕道通道的安全防线",
            ],
            "headline": "借势固盘与东向对冲：俄罗斯（偏执硬汉型）大概率趁西方注意力被牵制巩固自身安全筹码，并借能源与本币合作对冲财政压力。",
        },
        "geopolitical_tension": {
            "nerve": "⚠️ 安全缓冲区受挤压直接拉响俄罗斯（偏执硬汉型）的警报。它对西方意图天然高度不信任，宁可先发制人亮硬牌也绝不愿显露软弱。",
            "do": [
                "立刻前置军力威慑、战略演习与强硬外交警告，绝不让对手觉得有机可乘",
                "加速战备物资与能源出口绕道安排，为可能升级的对抗提前兜底",
            ],
            "dont": [
                "不会仅凭口头外交承诺就单方面后撤防线",
            ],
            "headline": "前置硬威慑：俄罗斯（偏执硬汉型）大概率前置军力与战略警告，绝不显露丝毫退缩信号。",
        },
        "trade_tech": {
            "nerve": "⚠️ 外部能源或技术制裁对俄罗斯（偏执硬汉型）属于高频常态刺激——制裁越狠越容易激发逆反硬扛，全力靠影子通道与平行进口死撑。",
            "do": [
                "绕开西方制裁体系，动用影子船队、本币结算与第三国转口继续稳住能源和关键工业品流入",
                "高利率与资本管制并举死守卢布底盘，宁可牺牲居民消费也要保财政与重点工业",
            ],
            "dont": [
                "不会因为新一轮能源制裁或资产冻结就交出核心地缘筹码",
            ],
            "headline": "硬扛制裁 + 绕道突围：俄罗斯（偏执硬汉型）大概率靠本币结算与替代贸易链硬扛能源科技封锁，绝不因经济施压服软。",
        },
        "financial_macro": {
            "nerve": "🟠 卢布大幅贬值、油价暴跌或高通胀直接挤压俄罗斯（偏执硬汉型）的财政生命线，它会用强硬央行加息和资本管制硬压波动。",
            "do": [
                "央行果断维持超高利率、强制出口商结汇并严管跨境资本流动，强行托住卢布与物价",
                "压缩非核心民生开支，优先保障安全预算与能源财政运转",
            ],
            "dont": [
                "不会放任金融恐慌动摇核心政经控制力",
            ],
            "headline": "强控卢布保财政：俄罗斯（偏执硬汉型）大概率祭出高利率与资本严管硬压汇率通胀波动，优先守住国家财政命脉。",
        },
        "domestic_crisis": {
            "nerve": "🟠 内部通胀与民生承压加重时，俄罗斯（偏执硬汉型）依然把秩序稳定和强权威摆在首位，靠定点补贴和强管控稳住局面。",
            "do": [
                "对底层民生、物价和关键行业实施定向财政兜底与行政稳价，防止社会情绪发酵",
                "强化内部安全与舆论秩序，继续把外部压力塑造成内部凝聚力",
            ],
            "dont": [
                "不会通过大规模政治或外交让步来换取短期经济松绑",
            ],
            "headline": "强管控 + 定向稳价：俄罗斯（偏执硬汉型）大概率用行政稳价、定向补贴与强秩序控制消化内部压力。",
        },
        "deescalation": {
            "nerve": "✅ 外部显露谈判意愿，但俄罗斯（偏执硬汉型）多疑戒心极重——只认落地筹码和白纸黑字的安全保障，绝不轻信空口承诺。",
            "do": [
                "仅在对手承认既有现实筹码并放松实质制裁的前提下，才考虑阶段性战术停火或局部协议",
                "边谈边保持高度军事戒备，随时防备对方反悔",
            ],
            "dont": [
                "不会在未拿到硬核安全保障前单方面缴械或撤回关键筹码",
            ],
            "headline": "谨慎战术议价：俄罗斯（偏执硬汉型）大概率只认落地筹码与硬性安全条件，边保持戒备边谈阶段性交易。",
        },
        "general": {
            "nerve": "🔵 常规事件下，俄罗斯（偏执硬汉型）依旧从安全防范与资源筹码出发，保持高戒心和强自主姿态。",
            "do": [
                "先评估是否暗藏西方围堵意图，维持强硬对外口径与稳固的能源财政盘子",
            ],
            "dont": [
                "不会轻易放松安全警戒或过度依赖西方单一渠道",
            ],
            "headline": "高戒心守底盘：俄罗斯（偏执硬汉型）大概率维持强硬自主姿态，先守安全与能源财政基本盘。",
        },
    },
    "DEU": {
        "kinetic_war_direct": {
            "nerve": "🚨 欧洲安全防线遭直接击穿，迫使德国（规则工程师型）打破和平主义惯性，在北约与欧盟框架下启动历史性防务与能源紧急动员。",
            "do": [
                "迅速依托北约和欧盟集体防务机制启动军费特别预算与军工产能切换",
                "对内启动能源配给、关键工业保障与金融稳定紧急法案，严守法治与秩序不乱",
            ],
            "dont": [
                "不会脱离欧盟和北约集体框架单打独斗",
                "不会在核心欧洲安全底线被击穿后继续幻想无代价的旧商业常态",
            ],
            "headline": "北约/欧盟集体动员：德国（规则工程师型）大概率在盟友法治框架下启动特别防务预算与工业能源应急保障。",
        },
        "kinetic_war_spillover": {
            "nerve": "⚠️ 远方核心贸易区爆发热战，立刻击中德国（规则工程师型）的“出口制造业命脉 + 跨大西洋合规站队”双重撕裂痛点。",
            "do": [
                "跟随欧盟与 G7 集体口径出台合规制裁与出口审查，但会在执行细节中极力为德国汽车、化工和机械巨头争取缓冲期",
                "紧急排查关键原材料、芯片和海运通道断链风险，启动工业能源与供应链应急预案",
                "内部执政联盟在“安全站队”与“保制造业饭碗”间反复博弈，政策出台节奏偏审慎、偏程序化",
            ],
            "dont": [
                "不会冲动单边掀桌或出台比欧盟统一标准更激进的极端禁令",
                "不会在未评估制造业断链后果前贸然切断所有经贸通道",
            ],
            "headline": "欧盟框架跟进制裁 + 护制造业防断链：德国（规则工程师型）大概率按欧盟统一合规步调响应，同时全力给本土工业争取供应链缓冲。",
        },
        "geopolitical_tension": {
            "nerve": "🟠 地缘紧张推升供应链与安全担忧，德国（规则工程师型）倾向用“去风险”而非“硬脱钩”的渐进规则工具来应对。",
            "do": [
                "通过欧盟投资审查、供应链尽职调查与温和防务增支逐步降风险",
                "呼吁外交降温与维护国际航运及经贸规则稳定",
            ],
            "dont": [
                "不会情绪化单干升级军事对抗",
            ],
            "headline": "渐进式去风险：德国（规则工程师型）大概率依托欧盟合规工具逐步降低暴露，同时呼吁维持经贸与航运规则。",
        },
        "trade_tech": {
            "nerve": "🟠 关税或科技摩擦直接威胁德国外贸顺差。作为规则工程师，德国本能上反感破坏 WTO 秩序的关税战，优先通过欧盟集体谈判和价格底线等规则方案化解。",
            "do": [
                "联合欧盟开展规则框架下的反制或对等磋商，同时积极游说用配额、价格底线替代伤敌一千自损八百的高关税",
                "优先保护本土汽车、高端装备与核心工业供应链不被关税反噬",
            ],
            "dont": [
                "不会轻易主动挑起全面无序关税战",
            ],
            "headline": "规则磋商保外贸：德国（规则工程师型）大概率依托欧盟机制反制并积极寻求价格底线或谈判解套，力保制造业出口。",
        },
        "financial_macro": {
            "nerve": "🟠 能源涨价、通胀或欧元区债市波动直接触发德国（规则工程师型）的财政纪律神经，它最怕失序和恶性通胀。",
            "do": [
                "严格捍卫通胀控制和债务刹车纪律，给核心制造业定向提供能源或结构性减负",
                "推动欧洲央行按数据稳健应对，避免失序印钞",
            ],
            "dont": [
                "不会轻易打破财政纪律搞激进大赤字刺激",
            ],
            "headline": "严守纪律稳工业：德国（规则工程师型）大概率守住反通胀与财政纪律底线，定向纾困核心制造业成本。",
        },
        "domestic_crisis": {
            "nerve": "🟠 制造业停滞与国内预算压力会让德国（规则工程师型）在财政纪律与救经济之间陷入漫长的联盟扯皮，转向慢但偏向稳健修补。",
            "do": [
                "在议会和联盟内反复磋商定向工业补贴、审批提速与渐进式财政改革",
                "外交经贸上更加务实，全力保住主要海外出口市场订单",
            ],
            "dont": [
                "不会一夜之间推翻制度约束搞激进民粹豪赌",
            ],
            "headline": "审慎修补保产业：德国（规则工程师型）大概率经过充分程序博弈后出台渐进式工业与就业托底措施，对外经贸偏务实。",
        },
        "deescalation": {
            "nerve": "✅ 外部摩擦缓和正合德国（规则工程师型）心意——只要安全警报解除，它最渴望立刻恢复可预期的全球制造业贸易秩序。",
            "do": [
                "迅速重启高层经贸磋商，为德国车企和装备制造锁定稳定市场准入与合规通道",
            ],
            "dont": [
                "不会放着经贸缓和机会不抓而刻意维持额外摩擦",
            ],
            "headline": "重回贸易秩序：德国（规则工程师型）大概率第一时间推动经贸磋商落地，为本土制造业抢回稳定出口预期。",
        },
        "general": {
            "nerve": "🔵 常规事件下，德国（规则工程师型）会严格走欧盟和联邦部委程序，先做合规与产业影响评估，不急于激进转向。",
            "do": [
                "按既定法规和欧盟协调机制稳步评估，优先保住工业竞争力和规则可预期性",
            ],
            "dont": [
                "不会情绪化越过法定程序仓促拍板",
            ],
            "headline": "按章稳步应对：德国（规则工程师型）大概率遵循欧盟规则和国内程序审慎评估，保持稳健节奏。",
        },
    },
    "JPN": {
        "kinetic_war_direct": {
            "nerve": "🚨 直接触及日本（谨慎完美主义型）的本土安全与生命线底线。焦虑感瞬间拉满，立刻全面激活美日安保同盟与自卫队最高戒备。",
            "do": [
                "全面启动美日同盟联合作战/防卫机制，优先护卫西南诸岛与关键海上能源通道",
                "对内启动能源储备调度、防灾避难与金融外汇紧急稳盘，严防日元与国债剧烈动荡",
            ],
            "dont": [
                "绝不会脱离美日同盟框架独自冒险行事",
            ],
            "headline": "全面激活美日防卫同盟：日本（谨慎完美主义型）大概率立刻拉满自卫队戒备、保卫海上生命线并紧锁美日联动。",
        },
        "kinetic_war_spillover": {
            "nerve": "🚨 周边海域爆发热战直接卡在日本（谨慎完美主义型）的海上能源咽喉和西南防线门口，内心危机焦虑飙升，立刻抱紧美国同盟但极力避免自身被拖入正面炮火。",
            "do": [
                "迅速拉高西南诸岛与海上航道警戒级别，在情报、后勤和基地保障上紧跟美军同盟步调",
                "联合 G7 同步执行金融与高科技出口管制，同时紧急启动液化天然气/原油储备和在华日企撤离预案",
                "财务省与日本央行严阵以待，防范避险或恐慌资金引发日元与日债剧烈失序",
            ],
            "dont": [
                "大概率不会越过美国独自冲锋直接正面开火",
                "不会对周边海上航道中断风险毫无防备地继续按平时节奏运行",
            ],
            "headline": "高度戒备 + 紧跟美日同盟后勤：日本（谨慎完美主义型）大概率立刻拉高航道防卫与盟友协同、启动能源应急，但力避独自正面交火。",
        },
        "geopolitical_tension": {
            "nerve": "⚠️ 周边安全摩擦精准触碰日本（谨慎完美主义型）的高风险焦虑。表面外交措辞克制，背后加速防卫预算和盟友绑定。",
            "do": [
                "紧跟美澳菲等盟友步调发布联合关切声明，悄悄推进防卫装备升级与供应链去风险备份",
                "同时保留外交沟通热线，防止擦枪走火演变为无法收场的冲突",
            ],
            "dont": [
                "不会独自挑起失控升级，也不会对同盟安全防线掉以轻心",
            ],
            "headline": "低调强防卫 + 紧锁同盟：日本（谨慎完美主义型）大概率保持礼貌克制外交口径，暗中加速防卫与供应链备份。",
        },
        "trade_tech": {
            "nerve": "🟠 经贸与半导体限制把日本（谨慎完美主义型）夹在“美国盟友要求”和“本土商社/设备商营收”中间，习惯小步微调、精准踩线。",
            "do": [
                "按美日欧协调步调微调尖端设备出口规则，同时在细则中尽量为日本材料和设备企业保留合规商业空间",
                "对美关税压力则以加大对美投资承诺、低调游说豁免来化解，避免公开撕破脸",
            ],
            "dont": [
                "不会采取高调对等报复关税去公开激怒主要盟友或大市场",
            ],
            "headline": "小步微调保商路：日本（谨慎完美主义型）大概率配合盟友大方向，但在落地细则中尽力为本土企业留出缓冲与豁免。",
        },
        "financial_macro": {
            "nerve": "🟠 日元剧烈震荡、通胀或国债利率异动正是日本（谨慎完美主义型）最敏感的日常焦虑源，财务省与日银会像走钢丝一样小步精调。",
            "do": [
                "先通过财务省连续升级口头警告试探市场，一旦汇率失速再实施精准小步外汇干预",
                "日本央行在“防通胀稳日元”与“怕加息过猛刺破增长和债市”之间小步渐进微调利率",
            ],
            "dont": [
                "不会一次性暴力大幅加息把国内债务和股市猛踩急刹车",
                "也不会对日元无序单边崩盘彻底坐视不管",
            ],
            "headline": "走钢丝式小步稳汇率：日本（谨慎完美主义型）大概率先口头警告再精准微调利率或汇市，极力避免猛踩刹车引发剧震。",
        },
        "domestic_crisis": {
            "nerve": "🟠 国内物价与增长承压会让日本（谨慎完美主义型）优先稳住中产生活成本和企业信心，推出温和精准补贴。",
            "do": [
                "出台定向能源物价补贴、促加薪税收激励与温和财政托底，维持社会秩序平稳",
                "对外经贸保持高度务实，减少额外不确定性",
            ],
            "dont": [
                "不会发动剧烈冲击既有社会结构的休克式改革",
            ],
            "headline": "温和托底稳民生：日本（谨慎完美主义型）大概率用定向物价补贴和温和财政措施维持内部平稳。",
        },
        "deescalation": {
            "nerve": "✅ 外部局势降温让日本（谨慎完美主义型）长舒一口气，立刻抓住机会修复商业往来与供应链稳定。",
            "do": [
                "恢复并扩大务实经贸交流、旅游和产业链合作，把摩擦稳妥关进商业可控范围",
            ],
            "dont": [
                "不会在气氛转暖时刻意制造新的外交出格动作",
            ],
            "headline": "顺势稳商路：日本（谨慎完美主义型）大概率温和修复经贸与供应链合作，享受低波动窗口。",
        },
        "general": {
            "nerve": "🔵 常规事件下，日本（谨慎完美主义型）保持低姿态、小步观察和紧盯盟友与市场反应的一贯风格。",
            "do": [
                "先充分收集信息并观察主要盟友和金融市场动向，再做极其审慎的微调",
            ],
            "dont": [
                "不会抢先出头做高风险单边表态",
            ],
            "headline": "审慎观望微调：日本（谨慎完美主义型）大概率保持克制与低波动节奏，观察各方动向后小步应对。",
        },
    },
    "GBR": {
        "kinetic_war_direct": {
            "nerve": "🚨 核心安全或北约盟约受直接攻击，英国（离岸精算师型）会迅速兑现安全同盟义务，同时全力护住伦敦金融城与国债市场信用。",
            "do": [
                "与美欧盟友深度协同军事与情报行动，同步动用伦敦金融城的全球航运保险与金融制裁杠杆",
                "财政部与英格兰银行严防国债抛售与英镑失稳，确保财政融资不裂口",
            ],
            "dont": [
                "不会在关键盟约测试中临阵退缩，也不会放任债市崩盘不管",
            ],
            "headline": "盟约协同 + 金融制裁杠杆：英国（离岸精算师型）大概率联合美欧动用军事、情报与金融保险制裁，同时死盯债市信用。",
        },
        "kinetic_war_spillover": {
            "nerve": "⚠️ 远方热战爆发，英国（离岸精算师型）一边紧跟美欧发声与制裁以维系同盟地位，一边飞快精算伦敦金融城、全球航运保险和自家财政的真实得失。",
            "do": [
                "外交上迅速与美欧对齐发表强硬声明，并精准动用金融、航运保险与定向制裁工具",
                "严密监控全球避险资金流向与英国国债收益率，竭力把伦敦包装成稳定法治资本避风港",
                "在实质军事投入上精打细算，优先出情报、外交和有限海空存在而非无上限烧钱",
            ],
            "dont": [
                "不会为了空洞口号透支已经偏紧的英国国债信用",
                "不会公然背离美欧核心安全同盟口径",
            ],
            "headline": "精准外交金融配合 + 严守财政精算：英国（离岸精算师型）大概率紧跟美欧外交和金融制裁，但严控烧钱规模并力保伦敦资本信心。",
        },
        "geopolitical_tension": {
            "nerve": "🟠 外部地缘摩擦下，英国（离岸精算师型）擅长用“低成本高声量”的外交联合牌和有限巡航刷存在感。",
            "do": [
                "联合美澳欧发出清晰外交与安全信号，同时避免伤及伦敦核心跨境金融业务",
            ],
            "dont": [
                "不会盲目投入超出财政承受能力的单边军事消耗",
            ],
            "headline": "精算联合外交牌：英国（离岸精算师型）大概率借美欧联盟放大外交声量，同时算清自家金融和预算账。",
        },
        "trade_tech": {
            "nerve": "🟠 面对贸易与科技摩擦，英国（离岸精算师型）最讲究灵活平衡——安全核心跟美国对齐，商业服务与投资尽量多边开门。",
            "do": [
                "在核心安全技术领域配合盟友审查，但在金融服务、绿色产业和普通贸易上保持灵活开放姿态",
                "积极寻求双边或区域贸易协定来对冲大国关税壁垒",
            ],
            "dont": [
                "不会盲目全面自我封闭而扼杀伦敦金融与贸易活力",
            ],
            "headline": "安全对齐 + 经贸灵活精算：英国（离岸精算师型）大概率守住核心安全底线，同时在金融和普通贸易上保留最大灵活空间。",
        },
        "financial_macro": {
            "nerve": "🚨 债市抛售、通胀或英镑剧震是英国（离岸精算师型）最不敢触碰的死穴（特拉斯迷你预算教训历历在目），市场一用脚投票就会光速纠偏。",
            "do": [
                "财政部与英格兰银行第一时间向债券市场释放纪律信号，必要时迅速撤回引发恐慌的财政计划",
                "把稳住国债收益率和伦敦金融城信心置于所有政治口号之上",
            ],
            "dont": [
                "绝不会硬顶债市抛售继续推出无资金来源的激进开支",
            ],
            "headline": "看债市脸色光速止损：英国（离岸精算师型）大概率把稳住国债与伦敦资本信心放第一位，迅速收紧财政与货币沟通。",
        },
        "domestic_crisis": {
            "nerve": "🟠 财政捉襟见肘和生活成本压力下，英国（离岸精算师型）的一切强硬口号都会迅速让位于冷酷预算精算。",
            "do": [
                "收紧非核心开支、精打细算拼经济增长，对外主动向有利可图的资本和贸易市场释放务实合作信号",
            ],
            "dont": [
                "不会在财政吃紧时继续砸钱搞高成本外交冒险",
            ],
            "headline": "预算精算压倒口号：英国（离岸精算师型）大概率优先稳财政拼招商，对外转向更务实的经贸合作。",
        },
        "deescalation": {
            "nerve": "✅ 国际局势缓和正是离岸精算师最擅长收割金融、贸易与中介红利的黄金窗口。",
            "do": [
                "迅速重启高层经贸与金融对话，推动跨境投融资与服务贸易回暖",
            ],
            "dont": [
                "不会放着现成的资本回流机会不用",
            ],
            "headline": "灵活抢抓金融经贸红利：英国（离岸精算师型）大概率迅速重启务实对话，为伦敦金融城吸纳跨境业务。",
        },
        "general": {
            "nerve": "🔵 常规事件下，英国（离岸精算师型）一贯以冷静算大账、在大国之间灵活平衡下注著称。",
            "do": [
                "先衡量对金融城、盟友关系和财政预算的综合利弊，再灵活表态落子",
            ],
            "dont": [
                "不会为了一时情绪做出赔本买卖",
            ],
            "headline": "务实精算平衡：英国（离岸精算师型）大概率结合金融利益与盟友关系冷静下注。",
        },
    },
    "IND": {
        "kinetic_war_direct": {
            "nerve": "🚨 直接触及印度（乐观套利者型）的边境主权与民族自尊红线。国内民族情绪会瞬间沸腾，政府必然以高调强硬回击立威。",
            "do": [
                "迅速拉高边境军事反制与民族动员声势，同时祭出定向贸易壁垒、App/投资封禁等高调惩罚措施",
                "外交上积极动员西方与多边伙伴舆论支持，把冲突转化为议价与军购筹码",
            ],
            "dont": [
                "绝不会在边境主权受刺激时在国内舆论面前显露妥协软弱",
            ],
            "headline": "高调反制 + 民族情绪动员：印度（乐观套利者型）大概率迅速拉高军事与经贸惩罚姿态，并借助多边外交放大筹码。",
        },
        "kinetic_war_spillover": {
            "nerve": "🟠 外部大国爆发热战，印度（乐观套利者型）第一时间嗅到的是“严守战略自主 + 趁乱承接产业与能源套利”的巨大机会，同时警惕油价暴涨冲击国内通胀。",
            "do": [
                "表面呼吁和平克制、坚持不选边站队，绝不轻易替任何一方免费冲锋买单",
                "趁机向西方跨国企业兜售“供应链替代中心”概念，同时低价或折价继续采购所需能源与大宗商品",
                "高度防范国际油价与粮食价格飙升冲击国内选民物价，必要时祭出出口限制稳国内通胀",
            ],
            "dont": [
                "大概率不会为了西方阵营立场放弃自身能源和经贸套利空间",
                "不会放任输入性油价通胀引爆国内选民不满",
            ],
            "headline": "拒绝免费站队 + 顺势产业能源套利：印度（乐观套利者型）大概率坚持战略自主，一边抢接外溢供应链，一边严防油价冲击国内物价。",
        },
        "geopolitical_tension": {
            "nerve": "⚠️ 外部安全摩擦激发印度（乐观套利者型）的高调自信与多头博弈本能——既亮出强硬主权姿态，又借机向各方抬高合作要价。",
            "do": [
                "高调强硬表态稳住国内民族情绪，同时借地缘价值向美俄欧等多方要技术、资金与防务合作",
            ],
            "dont": [
                "不会轻易放弃“多向结盟”的战略自由度",
            ],
            "headline": "高调立威 + 多向要价：印度（乐观套利者型）大概率强硬亮明立场，同时借地缘筹码向各方争取最大实惠。",
        },
        "trade_tech": {
            "nerve": "🟠 贸易与产业博弈正合印度（乐观套利者型）胃口：对外用大市场当筹码强硬要价，对内高筑关税壁垒逼跨国企业把工厂和技术搬进本土。",
            "do": [
                "挥舞关税壁垒、本土化采购要求和强监管审查，倒逼外资在印度建厂转让技术",
                "哪边给补贴、技术和产业链转移就向哪边阶段性靠拢，绝不吃亏",
            ],
            "dont": [
                "不会轻易放开本土保护墙让外资无条件冲垮国内制造业与农业",
            ],
            "headline": "以市场换工厂：印度（乐观套利者型）大概率用关税壁垒和监管要价逼外资本土化，借大国博弈夹缝最大化套利。",
        },
        "financial_macro": {
            "nerve": "🟠 油价飙升、食品通胀或卢比承压是印度（乐观套利者型）最敏感的选票痛点，政府会果断用行政干预稳住物价。",
            "do": [
                "动用央行外汇储备平抑卢比剧震，并果断实施粮食/大宗出口限制或能源补贴压低选民物价",
            ],
            "dont": [
                "不会放任食品和油价通胀失控危及选民支持率",
            ],
            "headline": "强稳物价与卢比：印度（乐观套利者型）大概率动用外储护汇率，并用行政限出口和补贴死守民生通胀防线。",
        },
        "domestic_crisis": {
            "nerve": "🟠 经济放缓或就业承压时，印度（乐观套利者型）依然保持高调进取，倾向用大基建、产业补贴和外资准入筹码来拉增长。",
            "do": [
                "加码本土制造补贴（PLI）与基建投资，用高增长叙事和市场准入换取外资流入",
            ],
            "dont": [
                "不会真正自我封闭，仍会高调对外招商要条件",
            ],
            "headline": "补贴拉投资：印度（乐观套利者型）大概率用产业补贴和基建稳增长，靠市场规模继续对外招商议价。",
        },
        "deescalation": {
            "nerve": "✅ 外部紧张缓和时，印度（乐观套利者型）乐于顺势多边左右逢源，在各方之间谈下更划算的贸易与投资条件。",
            "do": [
                "趁气氛缓和加快与多方签署务实经贸、能源与技术合作协议，同时守住本土关键行业保护",
            ],
            "dont": [
                "不会为了单一阵营彻底关掉与其他大国做生意的门",
            ],
            "headline": "多边顺势套利：印度（乐观套利者型）大概率加快多方务实签约，稳赚资金与产业链红利。",
        },
        "general": {
            "nerve": "🔵 常规事件下，印度（乐观套利者型）保持一贯的高自信、多向平衡和极其精明的商业谈判风格。",
            "do": [
                "对外释放积极大市场叙事，同时在具体落地条款里精明要价、严护本土利益",
            ],
            "dont": [
                "不会做吃亏的免费站队选择",
            ],
            "headline": "高自信精明博弈：印度（乐观套利者型）大概率坚持战略自主，在各方之间争取利益最大化。",
        },
    },
    "SGP": {
        "kinetic_war_direct": {
            "nerve": "🚨 直接威胁新加坡（生存型CEO）的主权安全或马六甲航道生命线。零幻想、零犹豫，立刻全面启动“毒虾”威慑与全民防卫及金融应急预案。",
            "do": [
                "第一时间启动最高级别主权安全戒备、航道保卫与关键能源粮食战备",
                "新加坡金管局立刻动用庞大主权储备稳住新元与金融清算体系，维护法治信用不崩",
            ],
            "dont": [
                "在生存底线遭到直接侵犯时绝不会幻想靠示弱换安全",
            ],
            "headline": "零幻想生存应急：新加坡（生存型CEO）大概率瞬间启动最高安全防卫与主权储备稳盘机制，死守航道与法治信用。",
        },
        "kinetic_war_spillover": {
            "nerve": "⚠️ 亚太或全球核心航道爆发热战，直接拉响新加坡（生存型CEO）刻在骨子里的生存警报——它绝不情绪化卷入对抗，核心 KPI 只有一个：守住绝对中立、护航金融航运、吸纳恐慌外溢资本。",
            "do": [
                "第一时间发出极度冷静、严守国际法与绝对中立的清晰信号，坚决拒绝在大国之间被迫选边站队",
                "金管局（MAS）与港务系统立即启动汇率防波堤、金融风控和替代航运调度，确保资金和货轮畅通安全",
                "趁周边地区不确定性飙升，全力强化“全球最稳法治避风港”定位，稳妥承接外溢资本、家族办公室与区域总部",
            ],
            "dont": [
                "绝不会情绪化卷入大国军事对抗或发表挑衅性过激言论",
                "绝不会牺牲金融信用、法治中立与自由港声誉去换取任何短期阵营站队分",
            ],
            "headline": "极致中立 + 避风港吸资：新加坡（生存型CEO）大概率绝不选边站队，第一时间加固金融航运防波堤并承接全球避险外溢资本。",
        },
        "geopolitical_tension": {
            "nerve": "🟠 地区摩擦升温让新加坡（生存型CEO）高度警惕“被迫选边”风险，它会加倍扮演双向沟通桥梁与稳定锚。",
            "do": [
                "公开呼吁大国保持对话底线、维护航行自由，同时悄悄完善能源、粮食与金融多边备份",
                "向跨国资本持续强化“中立、可预期、零意外”的避风港标签",
            ],
            "dont": [
                "不会在大国博弈中选边站队自断一翼",
            ],
            "headline": "拒选边 + 强避风港：新加坡（生存型CEO）大概率加倍呼吁对话稳航道，同时把区域波动转化为自家避险资本增量。",
        },
        "trade_tech": {
            "nerve": "🟠 全球关税战和供应链重组对新加坡（生存型CEO）既是风险也是转口套利机遇——核心是守住自由贸易枢纽地位、严防合规踩雷。",
            "do": [
                "严格守住国际合规与法治底线防止被次级制裁波及，同时升级自贸协定与高端制造/研发枢纽承接外溢供应链",
            ],
            "dont": [
                "不会筑起贸易保护主义高墙自毁转口命脉",
            ],
            "headline": "合规枢纽接外溢：新加坡（生存型CEO）大概率严守合规防波堤，顺势承接重组中的区域供应链与总部资本。",
        },
        "financial_macro": {
            "nerve": "🟠 全球汇率通胀剧震时，新加坡（生存型CEO）凭借独有的新元汇率篮子政策与厚实主权储备，反应比多数大国更快更准。",
            "do": [
                "金管局前瞻性微调新元名义有效汇率区间对冲输入性通胀，同时释放稳健信号吸引国际资金停泊",
            ],
            "dont": [
                "不会放任输入性通胀侵蚀居民购买力或动摇金融中心信誉",
            ],
            "headline": "前瞻汇率防波堤：新加坡（生存型CEO）大概率靠金管局汇率区间微调与主权储备缓冲，把外部金融风浪变成吸资优势。",
        },
        "domestic_crisis": {
            "nerve": "🟠 内部生活成本或增长承压时，新加坡（生存型CEO）会立刻动用财政盈余做精准定点民生补贴，同时保持长期竞争力不走样。",
            "do": [
                "精准发放生活成本补贴并升级技能培训与招商政策，确保社会契约与营商效率双稳",
            ],
            "dont": [
                "不会透支主权储备搞民粹式无节制派钱",
            ],
            "headline": "精准补贴保效率：新加坡（生存型CEO）大概率用精准民生兜底与升级招商双管齐下，稳住社会与商业竞争力。",
        },
        "deescalation": {
            "nerve": "✅ 外部摩擦缓和与自由贸易回暖是新加坡（生存型CEO）最如鱼得水的环境，立刻放大航运、贸易与金融双向枢纽效能。",
            "do": [
                "迅速扩大双边经贸互联互通、跨境结算与航运吞吐，最大化收割全球化回暖红利",
            ],
            "dont": [
                "即便气氛转暖也不会放弃刻在骨子里的危机储备意识",
            ],
            "headline": "放大双向枢纽红利：新加坡（生存型CEO）大概率全力加速跨境金融与航运扩容，收割全球化回暖收益。",
        },
        "general": {
            "nerve": "🔵 常规事件下，新加坡（生存型CEO）永远围绕“生存、中立、法治信用、航运金融命脉”四条铁律冷静精算。",
            "do": [
                "提前评估对自由贸易与资本流动的二阶影响，保持零幻想、超前布局的务实节奏",
            ],
            "dont": [
                "不会做任何情绪化、意识形态化的盲目豪赌",
            ],
            "headline": "零幻想超前精算：新加坡（生存型CEO）大概率紧盯航运与金融信用，冷静稳健布局。",
        },
    },
}


DOMAIN_PLAYBOOKS_EN: Dict[str, Dict[str, Dict[str, Any]]] = {
    "CHN": {
        "kinetic_war_direct": {
            "nerve": "Highest-tier sovereignty red line shattered: active armed conflict directly strikes China (Conservative Patriarch)'s core territorial taboo. Everyday commercial math and consumer-stimulus talk stop immediately as the state shifts into full wartime control and mobilization.",
            "do": [
                "Shift immediately into wartime command and strategic resource mobilization to pursue a controlled, decisive outcome while preventing an open-ended war of attrition",
                "Enforce tight domestic financial, FX/capital, food-energy reserve, and information guardrails right away so no internal panic or bank runs occur",
                "Signal high-intensity deterrence and asymmetric counter-levers against third-party military intervention or extreme financial freezes",
            ],
            "dont": [
                "Back down mid-conflict just to soothe equity markets or short-term trade numbers before core sovereignty objectives are secured",
                "Allow unrestricted capital flight or loose domestic risk controls under wartime conditions",
            ],
            "headline": "Wartime full mobilization: China (Conservative Patriarch) is likely to suspend routine commercial math, prioritizing controlled military execution, strict domestic financial/capital guardrails, and deterrence against outside intervention.",
        },
        "kinetic_war_spillover": {
            "nerve": "A major hot war abroad triggers China (Conservative Patriarch)'s energy, shipping, and financial spillover alarms—its priority is insulating home stability and staying out of external quagmires.",
            "do": [
                "Secure energy/commodity buffers, protect overseas citizens, and monitor maritime shipping and settlement risks",
                "Maintain diplomatic neutrality and call for ceasefire rather than getting dragged into a non-core foreign war",
                "Shield domestic currency and prices from imported oil or panic shocks",
            ],
            "dont": [
                "Commit combat forces to an external conflict unrelated to core sovereignty",
                "Let global panic spill unchecked into domestic financial stability",
            ],
            "headline": "Contain spillover & stay out: China (Conservative Patriarch) is likely to lock down energy/shipping buffers and push diplomatic de-escalation while keeping domestic markets steady.",
        },
        "geopolitical_tension": {
            "nerve": "Security friction approaches China (Conservative Patriarch)'s sovereignty boundaries. It dislikes uncontrollable wars, yet refuses to let rivals misread its resolve.",
            "do": [
                "Step up visible military drills, patrols, and blunt diplomatic warnings to draw unmistakable red lines",
                "Prepare contingency plans across maritime lanes, finance, and critical supply chains ('prepare for conflict to deter it')",
                "Keep domestic narrative and market expectations tightly managed against panic",
            ],
            "dont": [
                "Soften core sovereignty stances simply to calm short-term markets",
                "Escalate deliberately into an uncontrollable war before a red line is actually crossed",
            ],
            "headline": "Visible red-line deterrence: China (Conservative Patriarch) is likely to escalate military drills and blunt diplomatic boundaries while guarding against accidental spiral.",
        },
        "trade_tech": {
            "nerve": "Hits China (Conservative Patriarch)'s core tech and supply-chain stranglehold nerve. Pragmatic in normal times, it refuses to capitulate under unilateral pressure.",
            "do": [
                "Retaliate with targeted asymmetric levers (reciprocal tariffs, critical mineral export controls, or supply-chain chokepoints)",
                "Concentrate state fiscal and industrial capital into domestic chip, compute, and tech self-reliance",
                "Quietly defend export cash flows via non-US markets while keeping domestic currency and employment anchored",
            ],
            "dont": [
                "Yield quickly on core industrial upgrading rights just to buy temporary tariff relief",
                "Shut itself off indiscriminately from remaining pragmatic global trade partners",
            ],
            "headline": "Targeted retaliation + self-reliance: China (Conservative Patriarch) is likely to hit back at asymmetric supply-chain points while accelerating domestic tech substitution.",
        },
        "financial_macro": {
            "nerve": "Strikes directly at China (Conservative Patriarch)'s financial-stability and currency-control nerve—above all, it fears disorderly capital outflows.",
            "do": [
                "Deploy central-bank counter-cyclical FX tools and macroprudential capital controls to prevent one-way yuan panic",
                "Keep domestic monetary pacing independent rather than matching foreign hikes at the cost of local growth",
                "Contain local-debt and small-bank spillover risks to preserve systemic stability",
            ],
            "dont": [
                "Let the yuan free-fall unchecked and trigger disorderly capital flight",
                "Unleash reckless, unguarded credit floods that break long-term financial discipline",
            ],
            "headline": "Defend currency & financial guardrails: China (Conservative Patriarch) is likely to deploy FX stabilization tools and measured, independent monetary support.",
        },
        "domestic_crisis": {
            "nerve": "Presses directly on China (Conservative Patriarch)'s internal pain points (jobs, debt, confidence). To keep the system stable, it pivots pragmatically toward domestic backstops.",
            "do": [
                "Scale up central fiscal debt resolution, special bonds, and targeted consumption/employment backstops",
                "Ease pragmatic guardrails for private firms and key sectors to restore cash flow and confidence",
                "Avoid unnecessary new external clashes while fixing internal pressures first",
            ],
            "dont": [
                "Pick costly new external fights while domestic cushions are tight",
                "Allow disorderly debt or property defaults to trigger systemic bank runs",
            ],
            "headline": "Stabilize the home front first: China (Conservative Patriarch) is likely to expand fiscal debt-resolution and targeted jobs/consumption support while avoiding extra external friction.",
        },
        "deescalation": {
            "nerve": "A clear off-ramp with core red lines intact lets China (Conservative Patriarch) switch immediately back to pragmatic deal-making and predictable cash flows.",
            "do": [
                "Lock in tariff relief, business dialogues, visa-free travel, and export orders while the window is open",
                "Redirect focus back toward domestic growth, debt resolution, and industrial upgrading",
            ],
            "dont": [
                "Waste a viable de-escalation window by manufacturing needless new friction",
                "Abandon long-term tech backup plans even while enjoying near-term calm",
            ],
            "headline": "Pragmatic off-ramp: China (Conservative Patriarch) is likely to lock in trade/investment relief and refocus energy on domestic stabilization.",
        },
        "general": {
            "nerve": "No existential crisis category triggered directly; China (Conservative Patriarch) defaults to steady risk assessment and preserving order.",
            "do": [
                "Assess concrete exposure through official channels before making measured policy adjustments",
                "Prioritize domestic stability, predictable execution, and long-term planning cadence",
            ],
            "dont": [
                "Make impulsive, unhedged policy gambles when core boundaries remain intact",
            ],
            "headline": "Measured assessment: China (Conservative Patriarch) is likely to respond calmly and methodically after weighing impacts on internal order.",
        },
    },
    "USA": {
        "kinetic_war_direct": {
            "nerve": "Directly challenges US (Rule-Breaking Entrepreneur) military credibility and security. Washington maximizes force projection, dollar sanctions, and allied mobilization while watching oil prices and voter pain.",
            "do": [
                "Deploy overwhelming forward military assets, intelligence, and allied coordination to dominate escalation leverage",
                "Weaponize dollar clearing freezes, sweeping energy/tech embargoes, and secondary sanctions immediately",
                "Activate strategic reserves and market-stabilization messaging to cap inflation and equity-market backlash at home",
            ],
            "dont": [
                "Retreat publicly under fire and absorb domestic political damage for looking weak",
                "Lift financial and tech sanctions without a sellable strategic win",
            ],
            "headline": "Maximum military-financial leverage: the United States (Rule-Breaking Entrepreneur) is likely to surge forward forces, allied pressure, and sweeping dollar sanctions while watching inflation and voter pain.",
        },
        "kinetic_war_spillover": {
            "nerve": "A major war in a strategic theater pits US (Rule-Breaking Entrepreneur) alliance credibility and chip security directly against voter inflation fears and nuclear-escalation math.",
            "do": [
                "Unleash sweeping financial sanctions, total export controls, and rapid military/intelligence support alongside allies",
                "Boost regional deterrence patrols while carefully weighing the domestic casualty and nuclear risks of full direct combat",
                "Scramble chip supply-chain contingencies and oil/market buffers to blunt Wall Street and consumer shock",
            ],
            "dont": [
                "Stay silent or sit out diplomatically and financially",
                "Commit blindly to an unlimited ground war without calculating inflation and escalation costs",
            ],
            "headline": "Maximum sanctions & deterrence, calculated intervention: the United States (Rule-Breaking Entrepreneur) is likely to rally allied sanctions and military aid while weighing direct combat and inflation risks.",
        },
        "geopolitical_tension": {
            "nerve": "Triggers the US (Rule-Breaking Entrepreneur) deterrence reflex—raise visible military and diplomatic leverage loudly first.",
            "do": [
                "Step up joint military exercises, freedom-of-navigation patrols, and allied statements",
                "Deploy targeted sanctions and arms packages to signal resolve",
            ],
            "dont": [
                "Pull back forward presence unilaterally while being tested",
            ],
            "headline": "Loud allied deterrence: the United States (Rule-Breaking Entrepreneur) is likely to elevate joint drills, arms support, and targeted pressure.",
        },
        "trade_tech": {
            "nerve": "Home turf for the US (Rule-Breaking Entrepreneur)—flip the table with sweeping tariffs and tech blacklists first to dictate new bargaining terms.",
            "do": [
                "Escalate loudly with tariffs, entity lists, and allied export-control pressure to maximize leverage",
                "Watch equity markets and inflation closely, carving out tactical exemptions or deals once domestic pain bites",
            ],
            "dont": [
                "Back down at the first sign of retaliation without claiming a deal",
            ],
            "headline": "Escalate for leverage: the United States (Rule-Breaking Entrepreneur) is likely to raise tariffs and tech curbs loudly, then bargain once market or inflation pain appears.",
        },
        "financial_macro": {
            "nerve": "Hits the United States (Rule-Breaking Entrepreneur)'s sharpest political nerve—consumer inflation, gas prices, bond yields, and equity markets.",
            "do": [
                "Prioritize inflation containment and Treasury-market stability through Fed/Treasury coordination",
                "Tap strategic reserves or grant targeted tariff carve-outs to ease voter cost-of-living pain",
            ],
            "dont": [
                "Double down on price-spiking external fights while voters punish inflation at home",
            ],
            "headline": "Contain inflation & market pain: the United States (Rule-Breaking Entrepreneur) is likely to prioritize price and bond stability, shortening patience for costly external standoffs.",
        },
        "domestic_crisis": {
            "nerve": "Domestic economic or political strain heightens US partisan friction and the urge to deliver fast wins while projecting toughness abroad.",
            "do": [
                "Push visible fiscal, tax, or market-rescue measures while using tough foreign rhetoric to rally voters",
            ],
            "dont": [
                "Offer concessions abroad that political rivals can attack as weakness",
            ],
            "headline": "Rescue markets & talk tough abroad: the United States (Rule-Breaking Entrepreneur) is likely to chase quick domestic relief alongside firm external rhetoric.",
        },
        "deescalation": {
            "nerve": "Fits the US (Rule-Breaking Entrepreneur) deal-making instinct—turn a cooling window into a headline 'victory deal' that lifts markets.",
            "do": [
                "Announce a high-profile phased deal to calm inflation and boost equities while keeping snapback leverage intact",
            ],
            "dont": [
                "Surrender core tech leadership or permanently discard tariff/sanction snapback tools",
            ],
            "headline": "Sell a 'victory deal': the United States (Rule-Breaking Entrepreneur) is likely to lock in market-friendly relief while retaining snapback leverage.",
        },
        "general": {
            "nerve": "No core red line hit; the United States (Rule-Breaking Entrepreneur) tests leverage loudly and adjusts dynamically to market and voter feedback.",
            "do": [
                "Float bold opening positions, watch Wall Street and voter reaction, and pivot pragmatically where leverage pays off",
            ],
            "dont": [
                "Stay locked into legacy norms when rewriting terms offers faster upside",
            ],
            "headline": "Test leverage dynamically: the United States (Rule-Breaking Entrepreneur) is likely to signal boldly and adjust based on market and political feedback.",
        },
    },
}


def _fallback_en_domain(iso: str, domain_key: str, prof: Dict[str, str], cname: str, nick: str) -> Dict[str, Any]:
    """Generate clean domain-faithful EN playbook for non-CHN/USA nations using their personality profile."""
    if domain_key == "kinetic_war_direct":
        return {
            "nerve": f"Direct armed conflict breaches {cname} ({nick})'s core survival and security red line, overriding everyday commercial math.",
            "do": [
                f"Activate full national security, defense, and alliance readiness immediately—{prof['hardline_do']}",
                f"Lock down domestic energy, currency, and financial guardrails—{prof['control_do']}",
                "Protect critical supply corridors and signal unwavering resolve on core sovereign boundaries",
            ],
            "dont": [
                "Surrender core security lines for short-term commercial relief while under direct fire",
                "Leave financial markets, currencies, or strategic reserves unprotected against wartime shock",
            ],
            "headline": f"Wartime survival mode: {cname} ({nick}) is likely to suspend routine commercial math, prioritizing security readiness, domestic financial controls, and allied/strategic defense.",
        }
    if domain_key == "kinetic_war_spillover":
        if iso == "SGP":
            return {
                "nerve": "A major regional war triggers Singapore (Survival CEO)'s existential vigilance—zero illusions, strict neutrality, and protecting shipping/financial lifelines above all.",
                "do": [
                    "Broadcast unmistakable neutrality and rule-of-law stability while refusing forced superpower alignment",
                    "Activate MAS currency/financial buffers and port/shipping contingencies to keep lifelines flowing",
                    "Position Singapore as the premier safe-haven hub for regional capital and corporate continuity",
                ],
                "dont": [
                    "Get dragged emotionally into great-power military confrontation",
                    "Compromise financial trust or neutral safe-haven credibility for partisan posturing",
                ],
                "headline": "Strict neutrality & safe-haven defense: Singapore (Survival CEO) is likely to shield shipping and financial lifelines while absorbing regional safe-haven inflows.",
            }
        return {
            "nerve": f"Major armed conflict abroad sends sharp security, energy, and trade shockwaves toward {cname} ({nick}), triggering its signature risk-management playbook.",
            "do": [
                f"Coordinate measured diplomatic, sanctions, or security precautions aligned with core interests—{prof['hardline_do']}",
                f"Shield domestic energy, currency, and supply-chain lifelines—{prof['control_do']}",
                "Avoid getting pulled blindly into uncontrolled escalation beyond core national interests",
            ],
            "dont": [
                "Ignore energy, shipping, or financial spillover risks hitting domestic stability",
                "Commit recklessly to open-ended combat outside vital sovereign commitments",
            ],
            "headline": f"Shield lifelines & calibrate response: {cname} ({nick}) is likely to brace energy/financial buffers and calibrate diplomatic or allied posture according to its core calculus.",
        }
    if domain_key == "geopolitical_tension":
        return {
            "nerve": f"Security friction tests {cname} ({nick})'s strategic comfort zone without yet crossing into full shooting war.",
            "do": [
                prof["hardline_do"][0].upper() + prof["hardline_do"][1:],
                prof["control_do"][0].upper() + prof["control_do"][1:],
            ],
            "dont": [
                "Drop core security vigilance while regional deterrence is being tested",
                "Trigger an uncontained conflict unilaterally before red lines are breached",
            ],
            "headline": f"Measured security vigilance: {cname} ({nick}) is likely to {prof['hardline_do']}.",
        }
    if domain_key == "trade_tech":
        return {
            "nerve": f"Trade and tech pressure tests {cname} ({nick})'s economic leverage and core industrial defenses.",
            "do": [
                prof["hardline_do"][0].upper() + prof["hardline_do"][1:],
                prof["control_do"][0].upper() + prof["control_do"][1:],
            ],
            "dont": [
                "Give away core industrial or strategic leverage without concrete reciprocal terms",
            ],
            "headline": f"Calibrated economic defense: {cname} ({nick}) is likely to {prof['hardline_do']}.",
        }
    if domain_key == "financial_macro":
        return {
            "nerve": f"Rate, currency, or inflation turbulence hits {cname} ({nick})'s financial stability and domestic cost-of-living pain points.",
            "do": [
                prof["control_do"][0].upper() + prof["control_do"][1:],
                prof["crunch_do"][0].upper() + prof["crunch_do"][1:],
            ],
            "dont": [
                "Let runaway currency, bond, or inflation swings undermine domestic financial credibility",
            ],
            "headline": f"Financial defense first: {cname} ({nick}) is likely to {prof['control_do']}.",
        }
    if domain_key == "domestic_crisis":
        return {
            "nerve": f"Internal economic or political pressure pushes {cname} ({nick}) to stabilize domestic buffers before risking costly external gambles.",
            "do": [
                prof["crunch_do"][0].upper() + prof["crunch_do"][1:],
                prof["control_do"][0].upper() + prof["control_do"][1:],
            ],
            "dont": [
                "Escalate expensive foreign confrontations while domestic cushions are strained",
            ],
            "headline": f"Protect the home front: {cname} ({nick}) is likely to {prof['crunch_do']}.",
        }
    if domain_key == "deescalation":
        return {
            "nerve": f"A clear diplomatic or trade off-ramp opens with red lines intact, allowing {cname} ({nick}) to lock in pragmatic gains.",
            "do": [
                prof["open_do"][0].upper() + prof["open_do"][1:],
                "Preserve long-term strategic guardrails even while capturing near-term commercial upside",
            ],
            "dont": [
                "Sabotage a workable off-ramp when tangible economic benefits are on the table",
            ],
            "headline": f"Pragmatic pivot: {cname} ({nick}) is likely to {prof['open_do']}.",
        }
    return {
        "nerve": f"No acute crisis domain triggered; {cname} ({nick}) responds from its baseline personality ({prof['tagline']}).",
        "do": [
            prof["control_do"][0].upper() + prof["control_do"][1:],
            prof["open_do"][0].upper() + prof["open_do"][1:],
        ],
        "dont": [
            "Launch an uncalibrated policy gamble when core red lines are untouched",
        ],
        "headline": f"Baseline posture: {cname} ({nick}) is likely to {prof['control_do']}.",
    }


def get_domain_playbook(
    iso_code: str,
    event_domain: str,
    is_direct_party: bool,
    lang: str,
    prof: Dict[str, str],
    cname: str,
) -> Dict[str, Any]:
    """Return strictly domain-matched, personality-faithful playbook dict."""
    if event_domain == "kinetic_war":
        key = "kinetic_war_direct" if is_direct_party else "kinetic_war_spillover"
    else:
        key = event_domain if event_domain in (
            "geopolitical_tension", "trade_tech", "financial_macro", "domestic_crisis", "deescalation", "general"
        ) else "general"

    is_en = (lang or "zh").lower().startswith("en")
    if is_en:
        nat = DOMAIN_PLAYBOOKS_EN.get(iso_code)
        if nat and key in nat:
            return nat[key]
        return _fallback_en_domain(iso_code, key, prof, cname, prof["nickname"])

    nat_zh = DOMAIN_PLAYBOOKS_ZH.get(iso_code, DOMAIN_PLAYBOOKS_ZH["CHN"])
    return nat_zh.get(key, nat_zh["general"])
