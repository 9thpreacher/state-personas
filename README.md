# State Personas (`v1.1.0`) — 国家的性格 · 地缘政治与双边动态博弈推演沙盘

> **What if sovereign decisions aren't pure GDP spreadsheets—but stable National Personalities modulated by Economic Stress, Political Cycles, Status Signaling, and Mutual Physical Pain?**
>
> 一个**零第三方依赖即可运行**的开源地缘政治与国家性格控制论推演沙盘。`v1.1.0` 正式升级为 **`CHN (ISTJ) ↔ USA (ENTP)` 双脑闭环动态博弈引擎**，新增 **100 季度（2001Q1–2025Q4）严格扩展窗口贝叶斯滚动真盲测与块自助法显著性检验（`p < 0.05` / `p < 0.0005`）**，并公开封存带 SHA-256 哈希防篡改摘要的 **`2026Q2–2027Q4` 未来实盘预测账本**，接受公开打分检验。

---

## `v1.1.0` 核心升级 / What's New

* **🇨🇳↔🇺🇸 中美双脑闭环动态博弈（`GlobalPools`）**：废除静态外部黑箱，构建独立校验的 **美国 `ENTP` 规则重塑型大脑**（45 年 18 件客观历史抉择验证）与 **中国 `ISTJ` 严父大脑**，通过 4 大全球共享物理池（**美元流动性紧缩、关键矿产/供应链通胀痛感、全球贸易需求、东亚紧张度**）自然涌现对抗升级与痛感休战拐点。
* **📈 100 季度（25 年）严格扩展窗口贝叶斯滚动真盲测**：横跨中国入世至今 25 年（`2001Q1–2025Q4`，5 任美国总统、3 个中国政治周期），**零手工未来权重、零当季新闻剧透**——每季仅用 `[0 .. t-1]` 历史数据做时间衰减贝叶斯 MAP 逻辑回归与因果阈值校准，执行 6 层同口径消融并输出 `Brier`、`BSS`、`LogLoss`、`ROC-AUC`、`PR-AUC`、`5分箱 ECE` 与 **移动块自助法 `p-value`**。
* **🔐 公开时间戳实盘预测账本（`2026Q2–2027Q4`）**：见 [`forecasts/PROSPECTIVE_LEDGER.md`](forecasts/PROSPECTIVE_LEDGER.md) 与 [`forecasts/ledger_v1.1.0.json`](forecasts/ledger_v1.1.0.json)（SHA-256 封存摘要：`b2f61e774aa6021ce39473bc295e39482535f9cfdf3edc1a3f714a97c465beb2`），提前锁定未来 7 个季度的客观可证伪升级概率，拒绝事后诸葛亮。
* **⚡ 实时热点与黑天鹅预测器 + Web 交互推演台**：内置零依赖 FRED / Yahoo / WorldBank / Google News RSS 抓手与单页交互控制台（新增中美双脑联动、双边回放、32 季零剧透盲测与 100 季显著性检验面板）。

---

## 核心实证成绩单 / Empirical Benchmarks (`v1.1.0`)

### 1. 100 季度扩充 · 严格零剧透扩展窗口滚动真盲测（零手工未来权重）

| 消融模型（全员同套时间衰减 L2 求解器） | 15年全期 60 季 (`2011Q1–2025Q4`) Brier / BSS | 60 季 ROC-AUC / PR-AUC | 60 季 ECE | 大国博弈 32 季 (`2018Q1–2025Q4`) Brier / BSS | 32 季 ROC-AUC / PR-AUC | 块自助法显著性 (`B=2000, Block=4Q`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `M0` 历史基准率 | `0.2015` (`+0.000`) | `0.445` / `0.251` | `0.068` | `0.2470` (`+0.000`) | `0.268` / `0.262` | 基准 |
| `M1` 惯性基线（照抄上季） | `0.2377` (`-0.180`) | `0.520` / `0.270` | `0.170` | `0.2427` (`+0.018`) | `0.584` / `0.528` | — |
| `M2` 纯宏观（无性格零假设） | `0.2100` (`-0.042`) | `0.438` / `0.287` | `0.107` | `0.2504` (`-0.014`) | `0.344` / `0.331` | — |
| `M3` 宏观 + 现实主义 (GDP比+逆差) | `0.2095` (`-0.040`) | `0.352` / `0.267` | `0.054` | `0.2449` (`+0.008`) | `0.359` / `0.348` | — |
| `M4a` 纯客观性格模型（零先验纯ML） | `0.1883` (`+0.066`) | `0.599` / `0.441` | **`0.022`** | `0.1987` (`+0.196`) | `0.745` / `0.621` | 32季 vs 宏观 **`p = 0.0030`** |
| **`M5a` 纯客观性格模型（贝叶斯MAP）** | **`0.1798` (`+0.108`)** | **`0.673` / `0.490`** | **`0.055`** | `0.1817` (`+0.264`) | **`0.814` / `0.697`** | 60季 vs 宏观 **`p = 0.0455`** / vs 现实主义 **`p = 0.0460`** |
| **`M5b` 国家性格 + 舵手双层（贝叶斯）** | `0.1845` (`+0.084`) | **`0.688` / `0.509`** | `0.086` | **`0.1660` (`+0.328`)** | **`0.853` / `0.738`** | 32季 vs 宏观/现实主义 **`p < 0.0005`**；舵手增量 **`p = 0.0490`** |

*(注：近年连续 8 季严格 OOS `2024Q1–2025Q4`：`M5b` 取得 `Brier = 0.1936 (BSS = +0.253)`、`ROC-AUC = 0.800`、因果阈值预警 `Recall = 67% / FPR = 20%`；且期末机器自动学出的权重符号 100% 吻合心理学理论：`entp_tide_drive = +0.5868`，`pain_exhaustion_brake = -0.4336`。)*

### 2. 单国与双边历史校验基准

| 检验基准 / Benchmark | 模型形态 | Brier Score (越低越准) | 方向命中率 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| **1981–2025 美国 45 年客观硬数据（18 件抉择）** | 去性格零假设 → **校准 ENTP 模型** | `0.2957` → **`0.0363`** | `44.4%` → **`100.0%`** | 4D 动作 `RMSE = 0.1395` |
| **1978–2025 中国 47 年可证真决策（25 期）** | 去性格零假设 → **校准 ISTJ 模型** | `0.3250` → **`0.1339`** | `40.0%` → **`84.0%`** | 4D 动作 `RMSE = 0.1629` |
| **1998–2025 中国纯客观公开硬数据（19 期）** | 去性格零假设 → **ISTJ + 理智熔断** | `0.4346` → **`0.1236`** | `31.6%` → **`79.0%`** | 误差较零假设下降 **>70%** |
| **2018–2025 中美双边里程碑回测（`2024–25` OOS）** | 误差加权校准前 → **校准后（≤10%步长）** | `0.0512` → **`0.0396`** | **`100.0%` (`4/4` 双边同中)** | 严格样本外双边联合验证 |

---

## 公开锁定的 `2026Q2–2027Q4` 实盘预测摘要（Prospective Ledger）

完整可验证账本与客观判定标准见 [`forecasts/PROSPECTIVE_LEDGER.md`](forecasts/PROSPECTIVE_LEDGER.md)（`SHA-256: b2f61e774aa6021ce39473bc295e39482535f9cfdf3edc1a3f714a97c465beb2`）：

| 目标季度 | `M5a` 纯客观性格升级概率 | `M5b` 性格+舵手升级概率 | 风险等级 | 核心因果驱动 |
| :--- | :---: | :---: | :--- | :--- |
| **`2026Q2`** | `41.9%` | **`59.1%`** | `HIGH_ALERT` | 美中期选举潮汐启动（距投票 7 月） |
| **`2026Q3`** | `55.4%` | **`71.1%`** | `HIGH_ALERT` | **中期选举前冲刺峰值（距投票 4 月）** |
| **`2026Q4`** | `48.2%` | **`64.6%`** | `HIGH_ALERT` | 十月惊奇尾声 + 累积痛感刹车开始介入 |
| **`2027Q1`** | `19.9%` | **`31.6%`** | `ELEVATED_WATCH` | **选后痛感出清与阶段性降温窗口** |
| **`2027Q2`** | `36.6%` | **`52.3%`** | `HIGH_ALERT` | 新国会授权期 + 中方五年节点前摩擦 |
| **`2027Q3`** | `20.2%` | **`31.6%`** | `ELEVATED_WATCH` | 痛感刹车与换届前稳盘收敛 |
| **`2027Q4`** | `22.3%` | **`34.5%`** | `ELEVATED_WATCH` | 双边低烈度竞合平衡 |

---

## 快速上手 / Quickstart（Python 3.10+，零第三方依赖）

```bash
git clone https://github.com/9thpreacher/state-personas.git
cd state-personas

# 1. 启动交互式 Web 推演沙盘（默认打开 http://127.0.0.1:8765）
python3 -m simulator.web_app

# 2. 复现 100 季度（2001Q1-2025Q4）严格滚动真盲测与块自助法显著性检验
python3 -m simulator.walkforward_lab

# 3. 校验 2026Q2-2027Q4 公开预测账本的 SHA-256 防篡改完整性
python3 -m simulator.prospective_ledger --verify

# 4. 运行中美双脑 4 大物理池动态博弈、美国 45 年验证、双边历史回放与 32 季零剧透盲测
python3 -m simulator.bilateral_engine
python3 -m simulator.usa_verifier
python3 -m simulator.bilateral_backtest
python3 -m simulator.strict_quarterly_blind_test

# 5. 终端直接输入任意黑天鹅事件，获取 4D 反应与性格因果归因
python3 -m simulator.web_app --event "突发：美方宣布全面断供高端AI芯片并加征80%关税"

# 6. 运行全部 20 项自动化单元测试
python3 -m unittest simulator/test_simulator.py -v
```

---

## 项目结构 / Repository Layout

```text
├── 00-bible/
│   ├── theoretical-framework.md      # 完整心理学与控制论数学框架白皮书
│   └── nation-cards.json             # 8 大核心国家性格卡与历史后验校准记录
├── forecasts/
│   ├── PROSPECTIVE_LEDGER.md         # 2026Q2-2027Q4 公开时间戳实盘预测账本（可读版）
│   └── ledger_v1.1.0.json            # 带 SHA-256 摘要的机器可读封存预测文件
└── simulator/
    ├── models.py                     # 核心数据结构（TraitParameters, EnvironmentState）
    ├── engine.py                     # OCEAN × 政体潮汐 × ESI × 地位信号 × 理智熔断核心引擎
    ├── closed_loop.py                # 20 季度中国单国闭环反馈沙盘与精细冲击编译器
    ├── usa_benchmark.py              # 1981–2025 美国 18 件客观宏观硬数据决策库
    ├── usa_verifier.py               # 美国 ENTP 45 年独立校验与 <=10% 校准实验室
    ├── bilateral_engine.py           # CHN(ISTJ) ↔ USA(ENTP) 双脑闭环引擎 + 4 大 GlobalPools
    ├── bilateral_backtest.py         # 2018–2025 中美双边里程碑回放与误差加权校准
    ├── strict_quarterly_blind_test.py# 2018Q1–2025Q4 连续 32 季零剧透前瞻盲测
    ├── walkforward_lab.py            # 2001Q1–2025Q4 100 季扩展窗口贝叶斯盲测 + 块自助法检验
    ├── prospective_ledger.py         # 2026Q2–2027Q4 实盘预测生成器与 SHA-256 核验工具
    ├── data_pipeline.py              # 中国纯客观宏观硬数据水管（BIS/CGB/CPI-PPI/土地/Fed）
    ├── live_feeds.py                 # 实时 FRED/Yahoo/WorldBank/Google News RSS 抓手
    ├── event_oracle.py               # 黑天鹅事件预测器与 ISTJ 性格因果归因引擎
    ├── china_benchmark.py / china_verifier.py / historical_corpus.py / recursive_trainer.py / validation.py
    ├── web_app.py & static/index.html# 零依赖本地 Web 控制台与 CLI 入口
    └── test_simulator.py             # 20 项自动化行为不变量、双边博弈与统计显著性单元测试
```

---

## 诚实边界与下一步路线图 / Limitations & Roadmap

`v1.1.0` 已在 `CHN ↔ USA` 双边高压期达到准研究级统计显著性（`ROC-AUC 0.853`, `p < 0.0005`），但距离机构级生产系统仍有明确演进方向，欢迎社区通过 Issue / PR 共建 `v1.2+`：

- [x] **连续 100 季度全样本扩展窗口盲测 + 块自助法显著性检验**（已完成 `2001Q1–2025Q4`）
- [x] **美中双脑闭环动态博弈 + 4 大全球共享物理池**（已完成 `CHN ISTJ ↔ USA ENTP`）
- [x] **SHA-256 公开时间戳未来实盘预测账本**（已完成 `2026Q2–2027Q4` 锁定）
- [ ] **Phase 2 多国网络扩张**：接入 **俄罗斯（ISTP）/ 德国（ISFJ）/ 日本（ISFJ）** 独立客观校验大脑与 400+ 国家-季度多边面板
- [ ] **高频先行信号自动化水管**：接入 GDELT 外交冲突情绪流与全自动 FRED/海关季度 API，彻底替代早期年频宏观插值
- [ ] **蒙特卡洛 1,000 路径不确定性扇形图**：在连续 4D 动作空间输出概率置信带

---

## License

MIT License. 欢迎 Star、Fork、提 Issue 检验我们的 `2026Q2–2027Q4` 实盘预测与历史反例！
