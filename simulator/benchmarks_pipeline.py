"""Official Third-Party Academic & Macro Benchmark Data Pipeline (2000Q1 - Latest).

Ingests 100% objective, peer-reviewed external benchmark series (zero hand-coded labels):
  1. Caldara & Iacoviello (2022, AER) Geopolitical Risk Index (`data_gpr_export.dta` + daily):
       - Global GPR, GPRT (Threats), GPRA (Acts)
       - Country-specific: GPRC_CHN, GPRC_USA, GPRC_RUS, GPRC_DEU, GPRC_JPN, GPRC_GBR, GPRC_IND
       - Daily live GPRD, GPRD_THREAT, GPRD_ACT, GPRD_MA7, GPRD_MA30
  2. Caldara et al. (2020, JME) Trade Policy Uncertainty (`tpu_web_latest.xlsx`):
       - Monthly US/Global TPU (1960-latest) + Daily TPU (2015-latest)
  3. Davis, Liu & Sheng (2019, Stanford/NBER) China Mainland Newspapers EPU & TPU
     (`china_mainland_epu.xlsx`, built from People's Daily & Guangming Daily, 2000-latest):
       - CN_MAINLAND_EPU (China Economic Policy Uncertainty)
       - CN_MAINLAND_TPU (China Trade Policy Uncertainty)
  4. Baker, Bloom & Davis (2016, QJE) SCMP China EPU (`scmp_china_epu.xlsx`)
  5. 10 additional official FRED leading macro, uncertainty & trade series:
       - USEPUINDXM (US EPU), GEPUCURRENT (Global EPU), WUICHN (China WUI), WUIUSA (US WUI),
         VIXCLS (CBOE VIX), T10Y2Y (Yield Curve), DCOILWTICO (WTI Oil), PCOPPUSDM (Copper),
         XTIMVA01CNM667S (China Imports), XTEXVA01CNM667S (China Exports)

Saves a unified, reproducible quarterly & daily snapshot to `data/academic_benchmarks_cache.json`.
"""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from simulator.fred_gdelt_pipeline import (
    _date_to_quarter,
    _http_get_bytes,
    _parse_fred_csv,
    _quarter_agg_mean,
    _quarter_yoy_from_index,
    load_cached_fred_panel,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
BENCH_RAW_DIR = DATA_DIR / "benchmarks"
BENCH_CACHE_PATH = DATA_DIR / "academic_benchmarks_cache.json"

EXTRA_FRED_SERIES: Dict[str, str] = {
    "USEPUINDXM": "Baker-Bloom-Davis US News-Based EPU (Monthly)",
    "GEPUCURRENT": "Global Economic Policy Uncertainty (Monthly)",
    "WUICHN": "IMF/Stanford World Uncertainty Index — China (Quarterly)",
    "WUIUSA": "IMF/Stanford World Uncertainty Index — USA (Quarterly)",
    "VIXCLS": "CBOE VIX Equity Volatility Index (Daily)",
    "T10Y2Y": "10Y-2Y Treasury Yield Curve Spread (Daily)",
    "DCOILWTICO": "WTI Crude Oil Price (Daily, $/bbl)",
    "PCOPPUSDM": "Global Copper Price — China Industrial Proxy (Monthly, $/mt)",
    "XTIMVA01CNM667S": "China Total Goods Imports (Monthly, USD)",
    "XTEXVA01CNM667S": "China Total Goods Exports (Monthly, USD)",
}

ACADEMIC_URLS: Dict[str, Tuple[str, str]] = {
    "gpr_monthly_dta": ("https://www.matteoiacoviello.com/gpr_files/data_gpr_export.dta", "data_gpr_export.dta"),
    "gpr_daily_dta": ("https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.dta", "data_gpr_daily_recent.dta"),
    "tpu_xlsx": ("https://www.matteoiacoviello.com/tpu_files/tpu_web_latest.xlsx", "tpu_web_latest.xlsx"),
    "cn_mainland_epu_xlsx": ("https://www.policyuncertainty.com/media/China_Mainland_Paper_EPU.xlsx", "china_mainland_epu.xlsx"),
    "scmp_cn_epu_xlsx": ("https://www.policyuncertainty.com/media/SCMP_China_Policy_Uncertainty_Data.xlsx", "scmp_china_epu.xlsx"),
}


def _read_xlsx_sheet_rows(path: Path, sheet_name: str) -> List[List[str]]:
    """Zero-dependency pure-stdlib `.xlsx` sheet reader via zipfile + ElementTree."""
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        shared: List[str] = []
        if "xl/sharedStrings.xml" in names:
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            ns = {"a": sroot.tag.split("}")[0].strip("{")}
            for si in sroot.findall("a:si", ns):
                shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t")))
        if sheet_name not in names:
            return []
        root = ET.fromstring(zf.read(sheet_name))
        rows: List[List[str]] = []
        for row in root.iter():
            if not row.tag.endswith("}row"):
                continue
            vals: List[str] = []
            for c in row:
                if not c.tag.endswith("}c"):
                    continue
                ctype = c.attrib.get("t", "")
                v_el = next((ch for ch in c if ch.tag.endswith("}v")), None)
                v = v_el.text if (v_el is not None and v_el.text is not None) else ""
                if ctype == "s" and v.isdigit():
                    idx = int(v)
                    v = shared[idx] if idx < len(shared) else v
                vals.append(v)
            if any(vals):
                rows.append(vals)
        return rows


def _excel_serial_to_ymd(serial_str: str) -> str | None:
    try:
        n = int(float(serial_str))
        if n < 20000 or n > 60000:
            return None
        dt = datetime(1899, 12, 30) + timedelta(days=n)
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        return None


def _parse_china_mainland_epu_tpu(path: Path) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    """Parse Davis-Liu-Sheng (2019) People's Daily/Guangming Daily EPU (sheet3) & TPU (sheet4) from 2000+."""
    def _extract(sheet: str) -> List[Tuple[str, float]]:
        out: List[Tuple[str, float]] = []
        for r in _read_xlsx_sheet_rows(path, sheet)[1:]:
            if len(r) < 3:
                continue
            try:
                yr = int(float(r[0]))
                mo = int(float(r[1]))
                val = float(r[2])
                if 2000 <= yr <= 2030 and 1 <= mo <= 12:
                    out.append((f"{yr:04d}-{mo:02d}-01", val))
            except ValueError:
                continue
        return out

    return _extract("xl/worksheets/sheet3.xml"), _extract("xl/worksheets/sheet4.xml")


def _parse_scmp_epu(path: Path) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    for r in _read_xlsx_sheet_rows(path, "xl/worksheets/sheet1.xml")[1:]:
        if len(r) < 3:
            continue
        try:
            yr = int(float(r[0]))
            mo = int(float(r[1]))
            val = float(r[2])
            if 2000 <= yr <= 2030 and 1 <= mo <= 12:
                out.append((f"{yr:04d}-{mo:02d}-01", val))
        except ValueError:
            continue
    return out


def _parse_caldara_tpu(path: Path) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    """Parse Caldara et al. (2020 JME) monthly TPU (sheet3) & daily TPU (sheet5)."""
    monthly: List[Tuple[str, float]] = []
    for r in _read_xlsx_sheet_rows(path, "xl/worksheets/sheet3.xml"):
        if len(r) < 5:
            continue
        ymd = _excel_serial_to_ymd(r[0])
        if not ymd or ymd < "2000-01-01":
            continue
        try:
            monthly.append((ymd, float(r[4])))
        except ValueError:
            continue

    daily: List[Tuple[str, float]] = []
    for r in _read_xlsx_sheet_rows(path, "xl/worksheets/sheet5.xml"):
        if len(r) < 4:
            continue
        ymd = _excel_serial_to_ymd(r[0])
        if not ymd or ymd < "2015-01-01":
            continue
        try:
            daily.append((ymd, float(r[3])))
        except ValueError:
            continue

    return monthly, daily


def _parse_caldara_gpr(monthly_path: Path, daily_path: Path) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
    """Parse Caldara & Iacoviello (2022 AER) monthly country GPRs and daily recent GPR via pandas.read_stata."""
    import pandas as pd

    df = pd.read_stata(monthly_path)
    df["month"] = pd.to_datetime(df["month"])
    df = df[df["month"] >= "2000-01-01"].copy()
    keep_cols = [
        c for c in ("GPR", "GPRT", "GPRA", "GPRC_CHN", "GPRC_USA", "GPRC_RUS", "GPRC_DEU", "GPRC_JPN", "GPRC_GBR", "GPRC_IND")
        if c in df.columns
    ]
    df["quarter"] = df["month"].dt.year.astype(str) + "Q" + ((df["month"].dt.month - 1) // 3 + 1).astype(str)
    q_df = df.groupby("quarter")[keep_cols].mean()

    q_gpr: Dict[str, Dict[str, float]] = {}
    for q, row in q_df.iterrows():
        q_gpr[str(q)] = {c.lower(): round(float(row[c]), 4) for c in keep_cols if pd.notna(row[c])}

    daily_info: Dict[str, Any] = {}
    if daily_path.exists():
        dfd = pd.read_stata(daily_path)
        dfd = dfd.dropna(subset=["GPRD"]).tail(30)
        if not dfd.empty:
            last = dfd.iloc[-1]
            dt_str = str(last["date"])[:10] if "date" in dfd.columns else str(last.get("DAY", ""))
            daily_info = {
                "latest_date": dt_str,
                "gprd": round(float(last["GPRD"]), 2),
                "gprd_threat": round(float(last["GPRD_THREAT"]), 2) if "GPRD_THREAT" in dfd.columns and pd.notna(last["GPRD_THREAT"]) else None,
                "gprd_act": round(float(last["GPRD_ACT"]), 2) if "GPRD_ACT" in dfd.columns and pd.notna(last["GPRD_ACT"]) else None,
                "gprd_ma7": round(float(last["GPRD_MA7"]), 2) if "GPRD_MA7" in dfd.columns and pd.notna(last["GPRD_MA7"]) else None,
                "gprd_ma30": round(float(last["GPRD_MA30"]), 2) if "GPRD_MA30" in dfd.columns and pd.notna(last["GPRD_MA30"]) else None,
            }
    return q_gpr, daily_info


def fetch_academic_benchmarks(download_fresh: bool = False, save_cache: bool = True) -> Dict[str, Any]:
    """Build or refresh the unified third-party benchmark panel (`2000Q1 - latest`)."""
    BENCH_RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download academic benchmark files if missing or refresh requested
    for key, (url, fname) in ACADEMIC_URLS.items():
        fpath = BENCH_RAW_DIR / fname
        if download_fresh or not fpath.exists() or fpath.stat().st_size < 1000:
            try:
                subprocess.run(["curl", "-sSL", "--fail", "--max-time", "25", "-o", str(fpath), url], check=False)
            except Exception:
                pass

    # 2. Download all 10 extra FRED leading series in parallel
    def _dl_fred(sid: str) -> Tuple[str, List[Tuple[str, float]]]:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2000-01-01"
        try:
            raw = _http_get_bytes(url, timeout=16).decode("utf-8", errors="replace")
            return sid, _parse_fred_csv(raw)
        except Exception:
            return sid, []

    fred_extra: Dict[str, List[Tuple[str, float]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for sid, pts in ex.map(_dl_fred, list(EXTRA_FRED_SERIES.keys())):
            fred_extra[sid] = pts

    # 3. Parse official academic datasets
    cn_epu_m, cn_tpu_m = _parse_china_mainland_epu_tpu(BENCH_RAW_DIR / "china_mainland_epu.xlsx")
    scmp_epu_m = _parse_scmp_epu(BENCH_RAW_DIR / "scmp_china_epu.xlsx")
    us_tpu_m, us_tpu_d = _parse_caldara_tpu(BENCH_RAW_DIR / "tpu_web_latest.xlsx")
    q_gpr, daily_gpr = _parse_caldara_gpr(
        BENCH_RAW_DIR / "data_gpr_export.dta",
        BENCH_RAW_DIR / "data_gpr_daily_recent.dta",
    )

    # 4. Aggregate into unified quarterly panel (`2001Q1 - 2026Q4`)
    q_cn_epu = _quarter_agg_mean(cn_epu_m)
    q_cn_tpu = _quarter_agg_mean(cn_tpu_m)
    q_scmp_epu = _quarter_agg_mean(scmp_epu_m)
    q_us_tpu = _quarter_agg_mean(us_tpu_m)
    q_us_epu = _quarter_agg_mean(fred_extra["USEPUINDXM"])
    q_gepu = _quarter_agg_mean(fred_extra["GEPUCURRENT"])
    q_wui_cn = _quarter_agg_mean(fred_extra["WUICHN"])
    q_wui_us = _quarter_agg_mean(fred_extra["WUIUSA"])
    q_vix = _quarter_agg_mean(fred_extra["VIXCLS"])
    q_t10y2y = _quarter_agg_mean(fred_extra["T10Y2Y"])
    q_oil_yoy = _quarter_yoy_from_index(_quarter_agg_mean(fred_extra["DCOILWTICO"]))
    q_copper_yoy = _quarter_yoy_from_index(_quarter_agg_mean(fred_extra["PCOPPUSDM"]))
    q_cn_imp_yoy = _quarter_yoy_from_index(_quarter_agg_mean(fred_extra["XTIMVA01CNM667S"]))
    q_cn_exp_yoy = _quarter_yoy_from_index(_quarter_agg_mean(fred_extra["XTEXVA01CNM667S"]))

    # Merge existing core 14-series FRED cache for complete macro context
    core_fred = (load_cached_fred_panel() or {}).get("quarterly", {})

    all_qs = [f"{yr}Q{qt}" for yr in range(2001, 2027) for qt in range(1, 5)]
    quarterly: Dict[str, Dict[str, Any]] = {}
    for q in all_qs:
        row: Dict[str, Any] = {}
        if q in core_fred:
            row.update(core_fred[q])
        if q in q_gpr:
            row.update(q_gpr[q])
        for k, src in [
            ("cn_mainland_epu", q_cn_epu),
            ("cn_mainland_tpu", q_cn_tpu),
            ("scmp_cn_epu", q_scmp_epu),
            ("us_tpu", q_us_tpu),
            ("us_epu", q_us_epu),
            ("global_epu", q_gepu),
            ("wui_chn", q_wui_cn),
            ("wui_usa", q_wui_us),
            ("vix", q_vix),
            ("t10y2y", q_t10y2y),
            ("oil_yoy_pct", q_oil_yoy),
            ("copper_yoy_pct", q_copper_yoy),
            ("cn_imports_yoy_pct", q_cn_imp_yoy),
            ("cn_exports_yoy_pct", q_cn_exp_yoy),
        ]:
            if q in src:
                row[k] = round(float(src[q]), 4)
        if row:
            quarterly[q] = row

    daily_tpu_info = {}
    if us_tpu_d:
        last_dt, last_val = us_tpu_d[-1]
        ma7 = sum(v for _, v in us_tpu_d[-7:]) / min(7, len(us_tpu_d))
        ma30 = sum(v for _, v in us_tpu_d[-30:]) / min(30, len(us_tpu_d))
        daily_tpu_info = {
            "latest_date": last_dt,
            "tpu_daily": round(last_val, 2),
            "tpu_ma7": round(ma7, 2),
            "tpu_ma30": round(ma30, 2),
        }

    payload = {
        "schema_version": "1.3.0",
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {
            "gpr": "Caldara & Iacoviello (2022, AER) Geopolitical Risk Index (1985-2026)",
            "tpu": "Caldara et al. (2020, JME) Trade Policy Uncertainty Index (1960-2026)",
            "cn_epu_tpu": "Davis, Liu & Sheng (2019, Stanford/NBER) China Mainland Newspapers EPU & TPU (2000-2026)",
            "scmp_epu": "Baker, Bloom, Davis & Wang (2013/2016 QJE) SCMP China EPU",
            "fred_extra": "Federal Reserve Economic Data (USEPUINDXM, GEPUCURRENT, WUICHN, WUIUSA, VIXCLS, T10Y2Y, Oil, Copper, CN Exports/Imports)",
        },
        "publication_lag_policy": {
            "daily_zero_lag": ["gprd", "gprd_threat", "gprd_act", "tpu_daily", "vix", "t10y2y", "usd_cny", "sp500"],
            "monthly_1m_lag": ["cn_mainland_epu", "cn_mainland_tpu", "us_tpu", "gprc_chn", "us_epu", "us_cpi", "cn_exports_yoy_pct"],
            "quarterly_1q_lag": ["us_int_rev", "us_cn_deficit_pct_gdp", "cn_bis_credit_pct_gdp", "wui_chn"],
        },
        "quarters_covered": len(quarterly),
        "extra_fred_loaded": sum(1 for v in fred_extra.values() if len(v) > 10),
        "extra_fred_total": len(EXTRA_FRED_SERIES),
        "live_daily_gpr": daily_gpr,
        "live_daily_tpu": daily_tpu_info,
        "latest_monthly_epu_tpu": {
            "cn_mainland_epu_last": {"date": cn_epu_m[-1][0], "value": round(cn_epu_m[-1][1], 2)} if cn_epu_m else None,
            "cn_mainland_tpu_last": {"date": cn_tpu_m[-1][0], "value": round(cn_tpu_m[-1][1], 2)} if cn_tpu_m else None,
            "us_tpu_last": {"date": us_tpu_m[-1][0], "value": round(us_tpu_m[-1][1], 2)} if us_tpu_m else None,
        },
        "quarterly": quarterly,
    }
    if save_cache:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        BENCH_CACHE_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def load_cached_academic_benchmarks() -> Dict[str, Any] | None:
    if not BENCH_CACHE_PATH.exists():
        return None
    try:
        return json.loads(BENCH_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


if __name__ == "__main__":
    out = fetch_academic_benchmarks(download_fresh=False, save_cache=True)
    print(f"=== 第三方权威学术与宏观基准水管构建完成 ===")
    print(f"覆盖季度: {out['quarters_covered']} 季 (2001Q1–2026Q4) | 新增FRED序列: {out['extra_fred_loaded']}/{out['extra_fred_total']}")
    print(f"实时日频 GPR (AER 2022): {out['live_daily_gpr']}")
    print(f"实时日频 TPU (JME 2020): {out['live_daily_tpu']}")
    print(f"最新月频 中国内地报刊 EPU/TPU: {out['latest_monthly_epu_tpu']}")
    for qk in ("2026Q1", "2026Q2", "2026Q3", "2026Q4"):
        r = out["quarterly"].get(qk, {})
        print(
            f"  {qk} | GPRC_CHN={r.get('gprc_chn')} GPRT={r.get('gprt')} | "
            f"CN_TPU={r.get('cn_mainland_tpu')} US_TPU={r.get('us_tpu')} | "
            f"CN_EPU={r.get('cn_mainland_epu')} | VIX={r.get('vix')} | CN_EXP_YoY={r.get('cn_exports_yoy_pct')}%"
        )
