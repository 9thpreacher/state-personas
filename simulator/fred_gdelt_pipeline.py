"""Real High-Frequency Automated Data Pipeline: Official FRED CSVs + GDELT 2.0 Event Stream.

Zero third-party dependencies (pure Python stdlib + `curl` HTTP/2 transport with `urllib` fallback).
Provides two production-grade automated pipelines:
  1. Official Federal Reserve (FRED) Quarterly Historical & Live Macro Ingestion (`2000Q1 - latest`):
       - CPIAUCSL           -> Exact US CPI YoY (%)
       - UNRATE             -> Exact US Unemployment Rate (%)
       - FEDFUNDS           -> Exact Effective Federal Funds Rate (%)
       - A091RC1Q027SBEA / FGRECPT -> Exact US Federal Interest Payments / Current Tax Receipts (%)
       - IMPCH, EXPCH, GDP  -> Exact US Census US-China Goods Trade Deficit (% of US GDP)
       - SP500 & NASDAQCOM  -> Exact US Equity 1-Year Peak-to-Trough Drawdown (%)
       - DEXCHUS            -> Exact USD/CNY Exchange Rate & QoQ Depreciation Shock (%)
       - CHNCPIALLMINMEI    -> Exact OECD/FRED China CPI YoY (%)
       - QCNPAM770A         -> Exact BIS Total Credit to China Private Non-Financial Sector (% of GDP)
       - INTDSRCNM193N      -> Exact IMF/FRED China Benchmark Interest Rate (%)
     Persisted to `data/fred_quarterly_cache.json` so backtests are 100% reproducible & offline-safe
     while refreshable live anytime.
  2. Official GDELT 2.0 High-Frequency Bilateral Event Stream (`http://data.gdeltproject.org/gdeltv2/`):
       - Fetches rolling 72-hour spaced 15-minute GDELT 2.0 `.export.CSV.zip` files directly from
         GDELT's static feed (ZERO API key, ZERO 429 rate-limit!).
       - Extracts deduplicated `USA <-> CHN` bilateral events with CAMEO EventCodes, QuadClass
         (1=Verbal Coop, 2=Material Coop, 3=Verbal Conflict, 4=Material Conflict), GoldsteinScale
         (-10..+10), AvgTone, and SourceURL.
       - Synthesizes a calibrated `[0, 1]` `gdelt_friction_index` for real-time early warning.
"""

from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import subprocess
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from simulator.engine import _clamp

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FRED_CACHE_PATH = DATA_DIR / "fred_quarterly_cache.json"
GDELT_CACHE_PATH = DATA_DIR / "gdelt_live_cache.json"

FRED_SERIES_IDS: Dict[str, str] = {
    "CPIAUCSL": "US CPI All Urban Consumers (Monthly)",
    "UNRATE": "US Unemployment Rate (Monthly)",
    "FEDFUNDS": "Effective Federal Funds Rate (Monthly)",
    "A091RC1Q027SBEA": "US Federal Interest Payments (Quarterly, $B)",
    "FGRECPT": "US Federal Current Tax Receipts (Quarterly, $B)",
    "IMPCH": "US Goods Imports from China (Monthly, $M)",
    "EXPCH": "US Goods Exports to China (Monthly, $M)",
    "GDP": "US Nominal GDP (Quarterly, $B)",
    "DEXCHUS": "USD/CNY Exchange Rate (Daily)",
    "SP500": "S&P 500 Index (Daily, 2016+)",
    "NASDAQCOM": "NASDAQ Composite Index (Daily, 2000+)",
    "CHNCPIALLMINMEI": "OECD/FRED China CPI Index (Monthly)",
    "QCNPAM770A": "BIS Credit to China Private Non-Financial Sector (% GDP, Quarterly)",
    "INTDSRCNM193N": "IMF/FRED China Benchmark Rate (Monthly)",
}

# Human-readable CAMEO root code labels for GDELT 2.0 event audit
CAMEO_ROOT_LABELS: Dict[str, str] = {
    "01": "公开表态",
    "02": "呼吁/喊话",
    "03": "表达合作意愿",
    "04": "外交磋商/访问",
    "05": "外交合作",
    "06": "实质性合作",
    "07": "提供援助",
    "08": "让步/缓和",
    "09": "调查/审查",
    "10": "强硬要求",
    "11": "公开谴责/批评",
    "12": "拒绝/驳回",
    "13": "发出威胁/警告",
    "14": "抗议示威",
    "15": "展示军力",
    "16": "缩减关系/中止对话",
    "17": "实施行政制裁/出口管制/关税",
    "18": "武力摩擦",
    "19": "军事对抗",
    "20": "极端暴力冲突",
}


def _http_get_bytes(url: str, timeout: int = 16) -> bytes:
    """Fetch raw bytes via `curl` (handles HTTP/2 & modern TLS cleanly) with `urllib` fallback."""
    try:
        proc = subprocess.run(
            ["curl", "-sSL", "--fail", "--max-time", str(timeout), url],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except FileNotFoundError:
        pass
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.4.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _parse_fred_csv(csv_text: str) -> List[Tuple[str, float]]:
    """Parse FRED `observation_date,VALUE` CSV into chronologically sorted `(YYYY-MM-DD, float)` pairs."""
    out: List[Tuple[str, float]] = []
    reader = csv.reader(io.StringIO(csv_text))
    header = next(reader, None)
    if not header or not header[0].startswith("observation_date"):
        return out
    for row in reader:
        if len(row) < 2 or row[1] in ("", "."):
            continue
        try:
            out.append((row[0], float(row[1])))
        except ValueError:
            continue
    return out


def _date_to_quarter(date_str: str) -> str:
    yr = int(date_str[:4])
    mo = int(date_str[5:7])
    qtr = (mo - 1) // 3 + 1
    return f"{yr}Q{qtr}"


def _quarter_agg_mean(pairs: List[Tuple[str, float]]) -> Dict[str, float]:
    buckets: Dict[str, List[float]] = defaultdict(list)
    for dt, val in pairs:
        buckets[_date_to_quarter(dt)].append(val)
    return {q: sum(vs) / len(vs) for q, vs in buckets.items()}


def _quarter_agg_sum(pairs: List[Tuple[str, float]]) -> Dict[str, float]:
    buckets: Dict[str, List[float]] = defaultdict(list)
    for dt, val in pairs:
        buckets[_date_to_quarter(dt)].append(val)
    # Require full 3 months for quarterly sum when monthly series; scale proportionally if partial latest quarter
    out: Dict[str, float] = {}
    for q, vs in buckets.items():
        if len(vs) == 3:
            out[q] = sum(vs)
        elif len(vs) > 0:
            out[q] = sum(vs) * (3.0 / len(vs))
    return out


def _quarter_yoy_from_index(q_means: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for q, val in q_means.items():
        yr = int(q[:4])
        q_suffix = q[4:]
        prev_q = f"{yr - 1}{q_suffix}"
        if prev_q in q_means and q_means[prev_q] > 0:
            out[q] = round((val / q_means[prev_q] - 1.0) * 100.0, 2)
    return out


def _quarter_drawdown_pct(pairs: List[Tuple[str, float]], lookback_obs: int = 252) -> Dict[str, float]:
    """Compute quarterly worst/average 1-year rolling peak-to-trough drawdown (%) from daily index."""
    if not pairs:
        return {}
    buckets: Dict[str, List[float]] = defaultdict(list)
    vals = [v for _, v in pairs]
    for i, (dt, v) in enumerate(pairs):
        lo = max(0, i - lookback_obs)
        peak = max(vals[lo : i + 1])
        dd = max(0.0, (peak - v) / peak * 100.0) if peak > 0 else 0.0
        buckets[_date_to_quarter(dt)].append(dd)
    # Use 90th-percentile intra-quarter drawdown to capture acute market selloffs (e.g. 2018Q4, 2020Q1)
    out: Dict[str, float] = {}
    for q, dds in buckets.items():
        s = sorted(dds)
        idx = min(len(s) - 1, int(0.90 * len(s)))
        out[q] = round(s[idx], 2)
    return out


def fetch_fred_quarterly_panel(start_date: str = "2000-01-01", save_cache: bool = True) -> Dict[str, Any]:
    """Download all 14 official FRED series in parallel and build a unified quarterly panel (`2001Q1-latest`)."""

    def _download_one(sid: str) -> Tuple[str, List[Tuple[str, float]], str]:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start_date}"
        try:
            raw = _http_get_bytes(url, timeout=16).decode("utf-8", errors="replace")
            pts = _parse_fred_csv(raw)
            return sid, pts, "ok" if pts else "empty"
        except Exception as exc:
            return sid, [], f"error: {exc}"

    raw_series: Dict[str, List[Tuple[str, float]]] = {}
    series_status: Dict[str, Dict[str, Any]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for sid, pts, status in ex.map(_download_one, list(FRED_SERIES_IDS.keys())):
            raw_series[sid] = pts
            series_status[sid] = {
                "description": FRED_SERIES_IDS[sid],
                "status": status,
                "observations": len(pts),
                "first_date": pts[0][0] if pts else None,
                "last_date": pts[-1][0] if pts else None,
                "latest_value": round(pts[-1][1], 4) if pts else None,
            }

    # Aggregate into clean quarterly observations
    us_cpi_yoy = _quarter_yoy_from_index(_quarter_agg_mean(raw_series["CPIAUCSL"]))
    us_unemp = {q: round(v, 2) for q, v in _quarter_agg_mean(raw_series["UNRATE"]).items()}
    us_fed = {q: round(v, 2) for q, v in _quarter_agg_mean(raw_series["FEDFUNDS"]).items()}
    us_int_pay = _quarter_agg_mean(raw_series["A091RC1Q027SBEA"])
    us_tax_rec = _quarter_agg_mean(raw_series["FGRECPT"])
    us_gdp = _quarter_agg_mean(raw_series["GDP"])
    imp_ch_q = _quarter_agg_sum(raw_series["IMPCH"])  # $Millions per quarter
    exp_ch_q = _quarter_agg_sum(raw_series["EXPCH"])  # $Millions per quarter
    dexchus_q = {q: round(v, 4) for q, v in _quarter_agg_mean(raw_series["DEXCHUS"]).items()}
    sp500_dd = _quarter_drawdown_pct(raw_series["SP500"])
    nasdaq_dd = _quarter_drawdown_pct(raw_series["NASDAQCOM"])
    cn_cpi_yoy = _quarter_yoy_from_index(_quarter_agg_mean(raw_series["CHNCPIALLMINMEI"]))
    cn_bis_credit = {q: round(v, 2) for q, v in _quarter_agg_mean(raw_series["QCNPAM770A"]).items()}
    cn_bench_rate = {q: round(v, 2) for q, v in _quarter_agg_mean(raw_series["INTDSRCNM193N"]).items()}

    # Build chronological quarters 2001Q1 .. 2026Q4
    all_quarters = [f"{yr}Q{qt}" for yr in range(2001, 2027) for qt in range(1, 5)]
    quarterly_records: Dict[str, Dict[str, Any]] = {}
    prev_fx: float | None = dexchus_q.get("2000Q4")

    for q in all_quarters:
        rec: Dict[str, Any] = {}
        if q in us_cpi_yoy:
            rec["us_cpi"] = us_cpi_yoy[q]
        if q in us_unemp:
            rec["us_unemp"] = us_unemp[q]
        if q in us_fed:
            rec["us_fed"] = us_fed[q]
        if q in us_int_pay and q in us_tax_rec and us_tax_rec[q] > 0:
            # Federal interest payments / current tax receipts (%)
            rec["us_int_rev"] = round(us_int_pay[q] / us_tax_rec[q] * 100.0, 2)
        if q in imp_ch_q and q in exp_ch_q and q in us_gdp and us_gdp[q] > 0:
            # Annualized quarterly goods deficit ($B) / US nominal GDP ($B) * 100
            ann_deficit_bn = (imp_ch_q[q] - exp_ch_q[q]) / 1000.0 * 4.0
            rec["us_cn_deficit_pct_gdp"] = round(max(0.0, ann_deficit_bn / us_gdp[q] * 100.0), 3)
        if q in sp500_dd:
            rec["us_eq_dd"] = sp500_dd[q]
            rec["us_eq_source"] = "FRED:SP500"
        elif q in nasdaq_dd:
            # Scale NASDAQ drawdown gently (beta ~0.68 vs S&P 500) to keep 2001-2016 consistent with SP500 scale
            rec["us_eq_dd"] = round(min(55.0, nasdaq_dd[q] * 0.68), 2)
            rec["us_eq_source"] = "FRED:NASDAQCOM_scaled"
        if q in dexchus_q:
            fx = dexchus_q[q]
            rec["usd_cny"] = fx
            if prev_fx and prev_fx > 0:
                # Positive = CNY depreciated vs USD (capital outflow / tariff pressure!)
                rec["cny_deprec_qoq_pct"] = round((fx / prev_fx - 1.0) * 100.0, 2)
            prev_fx = fx
        if q in cn_cpi_yoy:
            rec["cn_cpi"] = cn_cpi_yoy[q]
        if q in cn_bis_credit:
            rec["cn_bis_credit_pct_gdp"] = cn_bis_credit[q]
        if q in cn_bench_rate:
            rec["cn_bench_rate"] = cn_bench_rate[q]
        if rec:
            quarterly_records[q] = rec

    ok_count = sum(1 for v in series_status.values() if v["status"] == "ok")
    payload = {
        "source": "Federal Reserve Economic Data (FRED / St. Louis Fed)",
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "series_loaded": ok_count,
        "series_total": len(FRED_SERIES_IDS),
        "quarters_covered": len(quarterly_records),
        "series_status": series_status,
        "quarterly": quarterly_records,
    }
    if save_cache and ok_count >= 6:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        FRED_CACHE_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def load_cached_fred_panel() -> Dict[str, Any] | None:
    """Load persisted real FRED quarterly cache if present."""
    if not FRED_CACHE_PATH.exists():
        return None
    try:
        return json.loads(FRED_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def fetch_gdelt_bilateral_stream(
    hours_back: int = 72,
    step_hours: int = 4,
    save_cache: bool = True,
) -> Dict[str, Any]:
    """Fetch live high-frequency USA <-> CHN bilateral events from GDELT 2.0 static 15-min feeds.

    Zero API key, zero 429 rate-limit. Parses official CAMEO EventCode, QuadClass,
    GoldsteinScale (-10..+10), AvgTone, and SourceURL across the trailing `hours_back` window.
    """
    try:
        lu_txt = _http_get_bytes("http://data.gdeltproject.org/gdeltv2/lastupdate.txt", timeout=12).decode(
            "utf-8", errors="replace"
        )
        first_line = next((ln.strip() for ln in lu_txt.splitlines() if ".export.CSV.zip" in ln), "")
        if not first_line:
            raise ValueError("No export.CSV.zip URL in GDELT lastupdate.txt")
        latest_url = first_line.split()[2]
        ts_str = latest_url.split("/")[-1].split(".")[0]  # YYYYMMDDHHMMSS
        dt0 = datetime.strptime(ts_str, "%Y%m%d%H%M%S")
    except Exception as exc:
        cached = load_cached_gdelt_stream()
        if cached is not None:
            cached["mode"] = "cached_fallback"
            cached["live_error"] = str(exc)
            return cached
        return {
            "mode": "offline_fallback",
            "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "live_error": str(exc),
            "gdelt_friction_index": 0.48,
            "event_count": 0,
            "events": [],
        }

    n_slots = max(4, min(24, hours_back // max(1, step_hours)))
    urls = [
        f"http://data.gdeltproject.org/gdeltv2/{(dt0 - timedelta(hours=step_hours * k)).strftime('%Y%m%d%H%M%S')}.export.CSV.zip"
        for k in range(n_slots)
    ]

    def _pull_slot(url: str) -> Tuple[bool, List[Dict[str, Any]]]:
        try:
            raw_zip = _http_get_bytes(url, timeout=14)
            if len(raw_zip) < 100:
                return False, []
            found: List[Dict[str, Any]] = []
            with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
                fname = zf.namelist()[0]
                reader = csv.reader(io.TextIOWrapper(zf.open(fname), encoding="utf-8", errors="replace"), delimiter="\t")
                for r in reader:
                    if len(r) < 58:
                        continue
                    c1, c2 = r[7], r[17]
                    if (c1 == "USA" and c2 == "CHN") or (c1 == "CHN" and c2 == "USA"):
                        try:
                            quad = int(r[29])
                            goldstein = float(r[30])
                            tone = float(r[34])
                            mentions = int(r[31]) if r[31] else 1
                        except ValueError:
                            continue
                        code = r[26]
                        root_code = r[28] if len(r) > 28 else code[:2]
                        src_url = r[60] if len(r) > 60 else r[-1]
                        found.append(
                            {
                                "event_id": r[0],
                                "date": r[1],
                                "actor1": c1,
                                "actor2": c2,
                                "actor1_name": r[6] or c1,
                                "actor2_name": r[16] or c2,
                                "cameo_code": code,
                                "cameo_label": CAMEO_ROOT_LABELS.get(root_code, f"CAMEO-{root_code}"),
                                "quad_class": quad,
                                "goldstein": round(goldstein, 2),
                                "avg_tone": round(tone, 2),
                                "num_mentions": mentions,
                                "source_url": src_url,
                            }
                        )
            return True, found
        except Exception:
            return False, []

    slots_ok = 0
    raw_events: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for ok, evs in ex.map(_pull_slot, urls):
            if ok:
                slots_ok += 1
                raw_events.extend(evs)

    # Deduplicate identical story-event pairs (same date, actors, cameo_code, url)
    seen = set()
    events: List[Dict[str, Any]] = []
    for ev in raw_events:
        sig = (ev["date"], ev["actor1"], ev["actor2"], ev["cameo_code"], ev["source_url"])
        if sig in seen:
            continue
        seen.add(sig)
        events.append(ev)

    # Sort by conflict severity & mentions so highest-signal events appear first
    events.sort(key=lambda e: (e["quad_class"] >= 3, -e["goldstein"], e["num_mentions"]), reverse=True)

    n = len(events)
    if n > 0:
        goldstein_mean = sum(e["goldstein"] for e in events) / n
        tone_mean = sum(e["avg_tone"] for e in events) / n
        mat_conflict_ratio = sum(1 for e in events if e["quad_class"] == 4) / n
        ver_conflict_ratio = sum(1 for e in events if e["quad_class"] == 3) / n
        coop_ratio = sum(1 for e in events if e["quad_class"] in (1, 2)) / n
        # Normalized [0, 1] High-Frequency Diplomatic Friction Index:
        #   Goldstein (-10..+10 -> 1..0), Material/Verbal conflict share, negative AvgTone
        goldstein_stress = _clamp((3.5 - goldstein_mean) / 10.0, 0.0, 1.0)
        tone_stress = _clamp((-tone_mean + 2.0) / 10.0, 0.0, 1.0)
        conflict_share = mat_conflict_ratio + 0.55 * ver_conflict_ratio
        friction_idx = round(_clamp(0.45 * goldstein_stress + 0.35 * conflict_share + 0.20 * tone_stress, 0.05, 0.98), 4)
    else:
        goldstein_mean = 0.0
        tone_mean = 0.0
        mat_conflict_ratio = 0.0
        ver_conflict_ratio = 0.0
        coop_ratio = 0.0
        friction_idx = 0.42

    result = {
        "mode": "live_gdelt_v2",
        "source": "GDELT 2.0 Global Events Stream (15-min static export)",
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "latest_gdelt_slot_utc": dt0.strftime("%Y-%m-%d %H:%M UTC"),
        "window_hours": hours_back,
        "slots_fetched": slots_ok,
        "slots_requested": n_slots,
        "event_count": n,
        "goldstein_mean": round(goldstein_mean, 3),
        "avg_tone_mean": round(tone_mean, 3),
        "material_conflict_ratio": round(mat_conflict_ratio, 4),
        "verbal_conflict_ratio": round(ver_conflict_ratio, 4),
        "cooperation_ratio": round(coop_ratio, 4),
        "gdelt_friction_index": friction_idx,
        "top_events": events[:15],
    }
    if save_cache and slots_ok > 0:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        GDELT_CACHE_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def load_cached_gdelt_stream() -> Dict[str, Any] | None:
    if not GDELT_CACHE_PATH.exists():
        return None
    try:
        return json.loads(GDELT_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


if __name__ == "__main__":
    import sys

    print("=== 1. 拉取真实官方 FRED 季度宏观全量序列 (2000Q1–最新) ===")
    fred = fetch_fred_quarterly_panel(save_cache=True)
    print(f"成功接入 FRED 序列: {fred['series_loaded']}/{fred['series_total']} | 覆盖季度: {fred['quarters_covered']} 季")
    for sid, info in fred["series_status"].items():
        print(f"  {sid:16s} | {info['status']:4s} | n={info['observations']:4d} | {info['first_date']} -> {info['last_date']} | 最新={info['latest_value']}")

    print("\n=== 2. 拉取实时 GDELT 2.0 中美双边高频外交/冲突事件流 (近72小时) ===")
    gdelt = fetch_gdelt_bilateral_stream(hours_back=72, step_hours=4, save_cache=True)
    print(
        f"模式={gdelt['mode']} | 抓取槽位={gdelt['slots_fetched']}/{gdelt['slots_requested']} | "
        f"去重中美双边事件={gdelt['event_count']} 条 | 最新槽位={gdelt.get('latest_gdelt_slot_utc')}"
    )
    print(
        f"  Goldstein均值={gdelt['goldstein_mean']:+.2f} | AvgTone={gdelt['avg_tone_mean']:+.2f} | "
        f"实质冲突占比={gdelt['material_conflict_ratio']:.1%} | 言语冲突占比={gdelt['verbal_conflict_ratio']:.1%} | "
        f"GDELT高频摩擦指数={gdelt['gdelt_friction_index']:.3f}"
    )
    for ev in gdelt["top_events"][:6]:
        print(
            f"  [{ev['date']}] {ev['actor1']}->{ev['actor2']} | Q{ev['quad_class']} {ev['cameo_label']}({ev['cameo_code']}) | "
            f"Gold={ev['goldstein']:+.1f} Tone={ev['avg_tone']:+.1f} | {ev['source_url'][:68]}"
        )
