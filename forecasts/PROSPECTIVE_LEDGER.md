# State Personas `v1.1.0` — Tamper-Evident Prospective Forecast Ledger (`2026Q2–2027Q4`)

> **Zero-Hindsight Public Accountability**: All probabilities below are deterministically generated
> from the 100-quarter (`2001Q1–2025Q4`) Bayesian MAP Walk-Forward model (`M5a` / `M5b`) and the
> `CHN (ISTJ) ↔ USA (ENTP)` Dual-Brain GlobalPools engine, sealed with a canonical SHA-256 digest
> and committed publicly to GitHub so future quarters can be scored objectively with zero retroactive edits.

- **Model Release**: `v1.1.0`
- **Training Data Cutoff**: `2001Q1-2025Q4 (100 continuous quarters)`
- **Sealed Timestamp (UTC)**: `2026-12-27T17:29:00Z`
- **Canonical Payload SHA-256**: `b2f61e774aa6021ce39473bc295e39482535f9cfdf3edc1a3f714a97c465beb2`

## Objective Resolution Criteria (`y ∈ {0, 1}`)

> y = 1 (Major Bilateral Escalation) if, during the calendar quarter, either (a) the US enacts or formally announces a new tariff hike >=10pp on >=$20B of Chinese goods or a major new BIS/Export Control rule targeting Chinese semiconductors/AI/cloud/biotech, OR (b) China enacts a new retaliatory tariff package, critical-mineral/rare-earth export control tightening, or major sanctions against major US defense/tech firms, OR (c) a direct US-China military/Taiwan Strait crisis triggers formal carrier/blockade-level mobilization. Routine diplomatic rhetoric or maintaining existing tariffs = 0.

## Locked Quarterly Forecasts (`2026Q2–2027Q4`)

| Target Quarter | US Elect Clock | CHN Cycle Clock | `M5a` Pure Persona `P(Esc)` | `M5b` Dual-Layer `P(Esc)` | Risk Band | Dual-Brain Baseline Regime | Key Causal Drivers | Realized (`0/1`) |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- | :---: |
| **2026Q2** | `7m` | `19m` | **`41.9%`** | **`59.1%`** | `HIGH_ALERT (高危升级窗口)` | 竞合紧平衡（斗而不破） | 美中期选举潮汐峰值(距投票7月)；累积痛感刹车启动(E[痛]=0.42) | `PENDING` |
| **2026Q3** | `4m` | `16m` | **`55.4%`** | **`71.1%`** | `HIGH_ALERT (高危升级窗口)` | 竞合紧平衡（斗而不破） | 美中期选举潮汐峰值(距投票4月)；累积痛感刹车启动(E[痛]=0.55) | `PENDING` |
| **2026Q4** | `1m` | `13m` | **`48.2%`** | **`64.6%`** | `HIGH_ALERT (高危升级窗口)` | 竞合紧平衡（斗而不破） | 美中期选举潮汐峰值(距投票1月)；累积痛感刹车启动(E[痛]=0.61) | `PENDING` |
| **2027Q1** | `22m` | `10m` | **`19.9%`** | **`31.6%`** | `ELEVATED_WATCH (中高位摩擦警戒)` | 竞合紧平衡（斗而不破） | 选后新国会授权期(距大选22月)；中方五年换届临近(Δt=10月)；累积痛感刹车启动(E[痛]=0.55) | `PENDING` |
| **2027Q2** | `19m` | `7m` | **`36.6%`** | **`52.3%`** | `HIGH_ALERT (高危升级窗口)` | 竞合紧平衡（斗而不破） | 选后新国会授权期(距大选19月)；中方五年换届临近(Δt=7月)；累积痛感刹车启动(E[痛]=0.57) | `PENDING` |
| **2027Q3** | `16m` | `4m` | **`20.2%`** | **`31.6%`** | `ELEVATED_WATCH (中高位摩擦警戒)` | 竞合紧平衡（斗而不破） | 中方五年换届临近(Δt=4月)；累积痛感刹车启动(E[痛]=0.53) | `PENDING` |
| **2027Q4** | `13m` | `1m` | **`22.3%`** | **`34.5%`** | `ELEVATED_WATCH (中高位摩擦警戒)` | 竞合紧平衡（斗而不破） | 中方五年换届临近(Δt=1月)；累积痛感刹车启动(E[痛]=0.51) | `PENDING` |

## How to Independently Verify the Digest & Score Future Quarters

```bash
# Reproduce the exact locked predictions and verify canonical SHA-256 integrity
python3 -m simulator.prospective_ledger --verify
```

Once each quarter concludes, contributors or maintainers can record the realized binary outcome (`0` or `1`)
against the immutable `v1.1.0` Git tag and compute live prospective **Brier Score**, **LogLoss**, and **BSS**.
