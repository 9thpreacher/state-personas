# State Personas (`v1.4.0`) — Geopolitical & National-Personality Behavioral Simulator

> **Profile major nations like real psychological actors—combining stable national personality baselines, real-time macro/conflict pressures, and honest empirical falsification.**
>
> **用“国家性格画像 + 实时多维压力”推演大国行为倾向的开源预测系统与科学证伪实验室。**

---

## English Overview

### What's New in `v1.4.0`

* **Streamlined Bilingual (`EN / 中文`) 2-Feature Forecast Desk (`http://127.0.0.1:8765`)**: Zero sliders, zero technical acronyms on the frontend.
  1. **Trusted-Source Outlook Alerts**: Auto-ingests live official macro/FX data (Federal Reserve FRED), 72-hour global conflict streams (GDELT 2.0), and academic risk monitors (Caldara–Iacoviello GPR, JME TPU, China Mainland EPU, IMF/Stanford WUI), translating them into plain-language **personality-driven action forecasts** ("Likely Moves" vs. "Unlikely Moves") plus an 8-nation current mood & action radar (`CHN, USA, RUS, DEU, JPN, GBR, IND, SGP`).
  2. **Ask About Any Event**: Type any real or hypothetical scenario for any of the 8 major nations to see which psychological nerve or red line it hits, concrete likely vs. unlikely actions, 4-axis response shifts, and a 4-quarter trajectory.
* **Optional Zero-Dependency LLM Enhancer (`simulator/llm_enhancer.py`)**: Runs **100% offline with zero LLM API keys required** out of the box. Optionally connect any OpenAI-compatible API (OpenAI, DeepSeek, Gemini, or local Ollama) solely to parse complex multi-clause scenarios and tailor plain-language commentary—while probabilities, red-line triggers, and 4-axis math stay strictly locked inside the deterministic local engine.
* **Cross-Agent Bilingual Skill (`skills/state-personas/`)**: Trigger directly inside **Antigravity, Claude Code, Codex, or Cursor** with `state-forecast` / `nation-persona` (EN) or `国家推演` / `国家性格` (ZH)—no extra API key needed! Also available as a standalone 1-command installable skill repo: **[`9thpreacher/state-personas-skill`](https://github.com/9thpreacher/state-personas-skill)**.
* **213-Month Third-Party Objective Benchmark + Multi-Nation Falsification Lab**:
  * **Where the engine wins**: On 213 months (`2009–2026`) of zero-hand-labeled third-party US-China Trade Policy Uncertainty, our cross-signal model achieves **`76.1%` directional accuracy, `ROC-AUC = 0.847`, `Brier = 0.1625`**—statistically beating fitted AR(1) persistence (`0.1670`, paired block-bootstrap **`p = 0.041`**) and climatology (`0.2420`, `p < 0.0005`).
  * **Honest Scientific Disclosure (Falsification Results)**: We openly report what *did not* beat baselines. On single-dyad 100Q tests, static personality constants add negligible margin over electoral clocks and pain brakes (`ΔBrier = 0.0004–0.0008`). On our 7–8 nation panel (`714` GPR / `808` WUI country-quarters), pre-registered personality cards did **not** beat Country Fixed Effects + AR(1) (`0.2285` / `0.2147`), failed 200-draw random-card permutation tests (`p = 0.199–0.711`), and saw their univariate `OCEAN × Threat` effects absorbed once Selectorate regime constraints (`W`) entered the same regression. Moreover, opaque political congress forecasts currently score near coin-flip (`AUC = 0.470`). We treat national personality honestly as a **behavioral phenotype & structured profiling lens**, not a mystical predictor independent of institutions and macro inertia.
* **Rectified SHA-256 Prospective Forecast Ledger (`v1.3.0`)**: Separates already-past `2026Q2–2026Q4` as `HISTORICAL_RETROSPECTIVE` and seals strictly future `2027Q1–2028Q2` forecasts in [`forecasts/PROSPECTIVE_LEDGER.md`](forecasts/PROSPECTIVE_LEDGER.md) (`SHA-256: c505d5313cd8d1a62228c9c8237a0c0494ab413b2ced8072891e555288eaffda`).

### Quickstart (Python 3.10+, Core UI Runs Offline Out-of-the-Box)

```bash
git clone https://github.com/9thpreacher/state-personas.git
cd state-personas

# 1. Launch the Bilingual (EN/ZH) 2-Feature Forecast Desk -> http://127.0.0.1:8765
python3 -m simulator.web_app

# 2. Ask any event directly from the CLI (bilingual EN/ZH, zero LLM required)
python3 skills/state-personas/scripts/forecast_cli.py alerts --lang en
python3 skills/state-personas/scripts/forecast_cli.py ask \
  --event "The US imposes an 80% tariff and total AI chip ban on China" --iso CHN --lang en

# 3. Reproduce the 213-month third-party benchmark & 7-8 nation falsification lab
python3 -m simulator.unified_forecaster
python3 -m simulator.multination_panel

# 4. Verify SHA-256 integrity of the strictly future 2027Q1-2028Q2 prospective ledger
python3 -m simulator.prospective_ledger --verify

# 5. Run all 26 automated unit & behavioral invariant tests
python3 -m unittest simulator/test_simulator.py -v
```

### Honest Empirical Scorecard (`v1.4.0`, Zero Hand-Labeled Targets)

| Third-Party Benchmark | Sample | Directional Hit Rate | ROC-AUC | Model Brier | Fitted AR(1) Brier | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **US-China Trade Uncertainty (Monthly JME+CN TPU)** | 213 mo | **`76.1%`** | **`0.847`** | **`0.1625`** | `0.1670` | **Beats AR(1) (`p = 0.041`) & Climatology (`p < 0.0005`)** |
| **China Economic Policy Uncertainty (Monthly CN EPU)** | 213 mo | **`70.4%`** | **`0.803`** | `0.1865` | `0.1825` | Beats Climatology (`p < 0.0005`); trails AR(1) |
| **China Geopolitical Risk (Monthly AER GPRC)** | 213 mo | **`64.8%`** | `0.694` | `0.2173` | `0.2171` | Well calibrated (`ECE = 0.014`); ties AR(1) |
| **8-Nation Policy Uncertainty Panel (IMF/Stanford WUI)** | 536 OOS qtrs | `65.5%–67.5%` | `0.693–0.705` | `0.2178` (`M4`) | `0.2147` (`M0 FE+AR1`) | Personality cards do not beat `FE+AR1` (`perm p = 0.39–0.71`) |
| **7-Nation Geopolitical Risk Panel (AER GPRC)** | 476 OOS qtrs | `61.1%–63.0%` | `0.652–0.675` | `0.2357` (`M4`) | `0.2285` (`M0 FE+AR1`) | Personality absorbed by regime controls (`perm p = 0.20–0.21`) |
| **Political Congress Orientation (Semiannual)** | 34 half-yrs | — | `0.470` | `0.2517` | `0.2461` | Opaque internal agenda; reference only |

---

## 中文介绍

### `v1.4.0` 核心升级

* **极简中英双语（`EN / 中文`）双功能预测台（`http://127.0.0.1:8765`）**：零滑块、前台彻底清零学术缩写黑话：
  1. **近期形势提醒（按国家性格看接下来怎么出牌）**：自动同步美联储官方宏观与汇率、全球 72 小时新闻冲突流及权威学术风险监测，用大白话直接给出 **「性格怎么看」+「预计会做 / 大概率不做」**，并附 8 国（中/美/俄/德/日/英/印/新）当下脾气与动作倾向速览。
  2. **输入任意事件，看它会怎么做**：自由输入任何现实新闻或假设情景，自动识别或指定 8 国之一，输出**戳中哪根心理神经、是否踩中死穴红线、具体会做与不会做的动作清单、四维出牌力度变化与未来 4 季度演变节奏**。
* **可选接入大模型增强（`simulator/llm_enhancer.py`，零强制依赖）**：不填任何 API Key 即可 **100% 离线本地运行**；若想提升对复杂多转折长句的理解与贴合度，可在页面折叠抽屉或环境变量中选填任意 OpenAI 兼容接口（OpenAI / DeepSeek / Gemini / 本地 Ollama）——**核心概率与红线计算仍 100% 锁定在本地确定性引擎内**，大模型只负责两头语义理解与大白话润色。
* **跨平台双语 Agent Skill（`skills/state-personas/`）**：支持 **Antigravity、Claude Code、Codex、Cursor**，安装后无需任何额外 API Key，在聊天中直接敲关键词 **`国家推演`** / **`国家性格`**（或英文 **`state-forecast`** / **`nation-persona`**）即可唤醒本地引擎做实时推演！同时已单独发布为可一键安装的独立技能仓库：👉 **[`9thpreacher/state-personas-skill`](https://github.com/9thpreacher/state-personas-skill)**。
* **诚实透明的科学证伪披露**：
  * **真实有效的预测能力**：在 213 个月（`2009–2026`）第三方客观中美贸易不确定性盲测中，跨领域领先信号模型取得 **`76.1%` 方向命中率、`AUC = 0.847`、`Brier = 0.1625`**，显著跑赢拟合 AR(1) 惯性模型（`p = 0.041`）；经济政策压力与地缘风险月频命中率分别为 `70.4%` 与 `64.8%`。
  * **公开承认未通过检验的部分**：在单对中美双边中性消融测试以及 7–8 国跨国面板（含国家固定效应、对手理论控制、200 次随机打乱性格卡置换检验与留一国验证）中，当前手打分的 8 国性格卡**尚未**在样本外统计上跑赢“国家固定效应 + 自身惯性”或政体制度控制项，且政治大会内部议程黑箱度高（`AUC = 0.470`）。因此我们将“国家性格”清醒地定位为**制度、历史创伤与地缘处境压缩后的“行为画像与推演框架”**，并内置**冠军/挑战者影子门控**与严格面向未来的 **`2027Q1–2028Q2` SHA-256 账本**（[PROSPECTIVE_LEDGER.md](forecasts/PROSPECTIVE_LEDGER.md)），靠长期真实落地数据持续迭代。

### 项目结构 / Repository Layout

```text
├── 00-bible/                         # Theoretical whitepaper & 8-nation personality cards
├── forecasts/                        # SHA-256 sealed strictly future 2027Q1-2028Q2 prospective ledger
├── skills/state-personas/            # Cross-agent bilingual Skill (state-forecast / 国家推演)
├── data/                             # Compact cached official macro, conflict & multi-nation JSON panels
└── simulator/
    ├── web_app.py & static/index.html# Streamlined bilingual 2-feature Web UI & full REST APIs
    ├── simple_alerts.py              # Jargon-free bilingual (EN/ZH) outlook alerts & 8-nation pulse
    ├── event_oracle.py               # 8-nation event shock reaction & plain-language action engine
    ├── llm_enhancer.py               # Optional zero-dependency OpenAI-compatible / Ollama enhancer
    ├── unified_forecaster.py         # 213-month & quarterly BMA third-party objective benchmarks
    ├── multination_panel.py          # 7-8 nation FE + Rival-Theory + 200-perm placebo + LOCO-CV lab
    ├── fred_gdelt_pipeline.py        # Official Federal Reserve FRED + live 72h GDELT 2.0 stream
    ├── benchmarks_pipeline.py        # Official AER GPR, JME TPU & China Mainland EPU/TPU ingestion
    ├── daily_system.py               # Autonomous Frontstage/Backstage daily reports & Champion/Challenger gate
    ├── walkforward_lab.py            # 100-quarter expanding-window walk-forward & neutral-trait falsification
    ├── prospective_ledger.py         # SHA-256 future forecast ledger generator & verifier
    └── test_simulator.py             # 26 automated unit, behavioral invariant & falsification tests
```

---

## License

MIT License. Issues, PRs, and live scoring checks against our `2027Q1–2028Q2` prospective ledger are welcome!
