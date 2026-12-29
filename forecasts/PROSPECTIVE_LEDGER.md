# State Personas `v1.3.0` — Integrity-Rectified Prospective Forecast Ledger (`2027Q1–2028Q2`)

> **Audit Rectification Notice**: In `v1.1.0` (sealed `2026-12-27`), quarters `2026Q2–2026Q4` had already
> elapsed and therefore were NOT genuinely prospective. `v1.3.0` explicitly separates `2026Q2–2026Q4` as
> **Retrospective Audit** below (scored against realized official third-party data) and seals ONLY genuinely
> future quarters (**`2027Q1–2028Q2`**) driven directly by the empirically fitted walk-forward BMA models.

- **Model Release**: `v1.3.0`
- **Training Data Cutoff**: `2001Q1-2026Q4 (104 quarters)`
- **Sealed Timestamp (UTC)**: `2026-12-29T09:19:23Z`
- **Canonical Payload SHA-256**: `c505d5313cd8d1a62228c9c8237a0c0494ab413b2ced8072891e555288eaffda`

## 1. Objective Third-Party Resolution Criteria (Zero Subjective Coding)

> 100% Third-Party Objective Resolution (Zero Subjective Coding): (1) `trade_war_tpu`: y=1 iff realized quarterly Joint Log-TPU = 0.5*ln(CN_MAINLAND_TPU) + 0.5*ln(US_TPU) exceeds its strictly causal trailing 12-quarter mean (sources: Davis-Liu-Sheng Mainland EPU/TPU & Caldara et al. JME TPU); (2) `geopolitical_security_gpr`: y=1 iff realized quarterly ln(GPRC_CHN) exceeds its strictly causal trailing 12-quarter mean (source: Caldara & Iacoviello AER Geopolitical Risk Index); (3) `economic_policy_epu`: y=1 iff realized quarterly ln(CN_MAINLAND_EPU) exceeds its strictly causal trailing 12-quarter mean.

## 2. Locked Strictly-Future Forecasts (`2027Q1–2028Q2`, All Quarter-Ends > Lock Date)

| Target Quarter | Horizon | US Elect / CHN Cycle | Trade Friction (`Joint TPU`) [80% CI] | Geopolitical Risk (`GPRC_CHN`) [80% CI] | Econ Policy Stress (`CN_EPU`) [80% CI] | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2027Q1** | `+1Q` | `22m / 10m` | **`62.3%`** `[50%–75%]` | **`39.0%`** `[30%–48%]` | **`65.3%`** `[55%–75%]` | `PROSPECTIVE_LOCKED` |
| **2027Q2** | `+2Q` | `19m / 7m` | **`58.8%`** `[41%–77%]` | **`46.4%`** `[33%–60%]` | **`62.3%`** `[48%–76%]` | `PROSPECTIVE_LOCKED` |
| **2027Q3** | `+3Q` | `16m / 4m` | **`56.5%`** `[35%–78%]` | **`50.1%`** `[34%–66%]` | **`60.3%`** `[43%–77%]` | `PROSPECTIVE_LOCKED` |
| **2027Q4** | `+4Q` | `13m / 1m` | **`54.9%`** `[30%–80%]` | **`52.6%`** `[34%–71%]` | **`58.9%`** `[39%–79%]` | `PROSPECTIVE_LOCKED` |
| **2028Q1** | `+5Q` | `10m / 58m` | **`53.8%`** `[26%–82%]` | **`52.3%`** `[31%–73%]` | **`57.9%`** `[36%–80%]` | `PROSPECTIVE_LOCKED` |
| **2028Q2** | `+6Q` | `7m / 55m` | **`57.1%`** `[26%–88%]` | **`53.4%`** `[31%–76%]` | **`57.3%`** `[33%–81%]` | `PROSPECTIVE_LOCKED` |

## 3. Retrospective Audit of Already-Elapsed `2026Q2–2026Q4` (Honesty Disclosure)

| Quarter | Realized `GPRC_CHN` | Realized `CN_TPU / US_TPU` | Realized `CN_EPU` | Walk-Forward OOS `Trade / Geo / Econ` Actuals | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `2026Q2` | `1.412` | `158.91 / 194.88` | `276.44` | `0 / 1 / 0` | `HISTORICAL_RETROSPECTIVE` |
| `2026Q3` | `1.1448` | `228.53 / 221.88` | `287.61` | `0 / 1 / 0` | `HISTORICAL_RETROSPECTIVE` |
| `2026Q4` | `0.9384` | `336.82 / 233.42` | `330.67` | `1 / 0 / 1` | `HISTORICAL_RETROSPECTIVE` |

## 4. Independent Verification

```bash
python3 -m simulator.prospective_ledger --verify
```
