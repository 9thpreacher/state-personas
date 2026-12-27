# State Personas (`v1.0.0`) — 国家的性格 · 地缘政治与经济心理推演沙盘

> **What if sovereign decisions aren't pure GDP spreadsheets—but stable National Personalities modulated by Economic Stress, Political Cycles, Status Signaling, and Rationality Fuses?**
>
> 一个**零第三方依赖即可运行**的开源地缘政治与国家性格控制论推演沙盘。以现代心理学（大五人格 OCEAN + MBTI 原型）、行为经济学（前景理论、稀缺心态、高成本信号博弈、危机倒逼改革）与客观宏观数据水管为底座，支持**实时热点抓取、任意黑天鹅事件响应预测（附性格因果归因）、以及 1978–2025 历史证伪回测**。

---

## 核心特性 / Key Features

* **🧠 国家性格控制论底座**：将国家长期制度惯性与危机记忆参数化为 `OCEAN`（`O/C/E/A/N`）、**政体潮汐（Polity Tide $M_{cycle}(t)$）**、**内外双轨信用（$Cr_{ext}$ vs $Cr_{int}$）**与**创伤红线门控（Trauma Gate）**。
* **📉 科学经济压力引擎（ESI）与表观性格相移**：用 **BIS 偿债率 DSR、10 年期国债收益率、CPI/PPI、土地财政收入、青年失业率、股市回撤、美联储利率**（含停更/改口径惩罚项 `data_opacity_flag`）合成经济压力指数 `ESI`，通过前景理论与稀缺心态实时调制国家表观性格（$O_{eff}, N_{eff}$），并刻画**补偿性地位信号（Compensatory Status Signaling）vs 非对称对内汲取**以及 **Drazen-Grilli 危机倒逼改革阈值**。
* **🔥 高压力理智熔断（Dynamic Rationality Fuse）**：当综合应激或创伤红线突破阈值时，模拟注意力权重劫持，压制次要短期算账权重。
* **⚡ 实时热点与黑天鹅预测器（带性格归因）**：内置零依赖 HTTP/RSS 抓手（FRED / Yahoo Finance / World Bank / Google News RSS），输入任意中文/英文突发黑天鹅事件，即可输出 **4 维具体动作预判**（对内管控、产业备胎动员、对外非对称反制、务实开放松绑）、未来 8 季连锁推演，以及结构化 ISTJ 性格因果解释。
* **🔬 严格历史证伪与样本外验证**：内置去性格零假设对照、25 件中国历史重大抉择（1978–2025）回测、19 期纯客观公开硬数据盲测、以及带负面对照淘汰门禁的跨国 28 期滚动样本外（Walk-Forward OOS）自动递归引擎。

---

## 实证回测基准 / Empirical Benchmarks (`v1.0.0`)

| 检验基准 / Benchmark | 模型形态 | Brier Score (越低越准) | 方向命中率 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| **1998–2025 纯客观公开硬数据（19 期，零人肉打分）** | 去性格纯经济零假设 (Null) | `0.4346` | `31.6%` (`6/19`) | 抹平性格与潮汐后完全失真 |
| **1998–2025 纯客观公开硬数据（19 期，零人肉打分）** | **ISTJ 性格底座 + 理智熔断** | **`0.1236`** | **`79.0%` (`15/19`)** | 误差较零假设下降 **>70%** |
| **1978–2025 中国 47 年可证真决策（25 期）** | 去性格零假设 vs **校准 ISTJ 模型** | `0.3250` → **`0.1339`** | `40.0%` → **`84.0%`** | 4D 动作预测 `RMSE = 0.1629` |
| **跨国 28 期滚动样本外盲测（23 期 OOS，无未来泄露）** | `v1` 底座 → 递归收敛 `v4` | `0.1855` → **`0.1103`** | `73.9%` → **`87.0%`** | Brier 降幅 **`40.5%`**；门禁自动淘汰伪噪音因子 |

*(注：Brier Score = `0.00` 为完美预测，`0.25` 为抛硬币随机基准。)*

---

## 快速上手 / Quickstart（Python 3.10+，Web 控制台零第三方依赖）

```bash
git clone https://github.com/9thpreacher/state-personas.git
cd state-personas

# 1. 启动交互式 Web 推演沙盘（默认打开 http://127.0.0.1:8765）
python3 -m simulator.web_app

# 2. 终端直接输入任意黑天鹅事件，获取 4D 反应与性格归因
python3 -m simulator.web_app --event "突发：美方宣布全面断供高端AI芯片并加征80%关税"

# 3. 复现全部历史检验、纯客观数据盲测与自动递归进化审计
python3 -m simulator.data_pipeline
python3 -m simulator.china_verifier
python3 -m simulator.recursive_trainer

# 4. 运行全部 14 项单元测试
python3 -m unittest simulator/test_simulator.py -v
```

---

## 项目结构 / Repository Layout

```text
├── 00-bible/
│   ├── theoretical-framework.md   # 完整心理学与控制论数学框架白皮书
│   └── nation-cards.json          # 8 大核心国家性格卡与 47 年后验校准记录
└── simulator/
    ├── models.py                  # 核心数据结构（TraitParameters, EnvironmentState）
    ├── engine.py                  # OCEAN × 政体潮汐 × ESI × 地位信号 × 理智熔断核心引擎
    ├── closed_loop.py             # 20 季度闭环反馈沙盘与精细冲击编译器
    ├── data_pipeline.py           # 纯客观宏观硬数据水管（BIS/CGB/CPI-PPI/土地/Fed + 停更惩罚）
    ├── live_feeds.py              # 实时 FRED/Yahoo/WorldBank/Google News RSS 抓手与事件解析
    ├── event_oracle.py            # 黑天鹅事件预测器与 ISTJ 性格因果归因引擎
    ├── china_benchmark.py         # 1978–2025 中国 25 件可证真历史抉择库
    ├── china_verifier.py          # 中国单一模型零假设证伪与 <=10% 交叉校准实验室
    ├── historical_corpus.py       # 跨国 28 期多维历史库（中/美/日/德）
    ├── recursive_trainer.py       # 带严格样本外淘汰门禁的自动递归演进框架
    ├── validation.py              # A/B 消融、Walk-Forward 与 27 组灵敏度网格校验
    ├── web_app.py                 # 零依赖本地 Web 服务与 CLI 入口
    ├── static/index.html          # 单页交互式推演控制台（含 4 联 SVG 图表与大白话词典）
    └── test_simulator.py          # 14 项自动化行为不变量与历史基准单元测试
```

---

## 诚实边界与路线图 / Limitations & Roadmap

`v1.0.0` 目前聚焦将 **中国（`CHN / ISTJ`）** 单一国家底座打牢，外部世界作为清晰的“环境黑箱边界输入”。欢迎社区通过 Issue / PR 一起推进 `v2.0`：

- [ ] **连续季度全样本防假警报检验**（1998Q1–2025Q4 连续 112 季度流水，消除大事件选择偏差）
- [ ] **蒙特卡洛 500–1000 路径不确定性扇形图**（输出尾部概率置信区间而非单线确定值）
- [ ] **美欧日俄等国独立客观数据水管 + 真双边动态博弈闭环**（如 `CHN (ISTJ)` vs `USA (ENTP)` 双脑对弈）
- [ ] **GDELT 高频事件流自动接入**

---

## License

MIT License. 欢迎 Star、Fork、提 Issue 探讨模型假设与历史反例！
