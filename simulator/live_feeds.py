"""Live Macroeconomics & Hot-News RSS Feed Ingestion + Black-Swan Event Parser.

Uses pure Python standard library (`urllib.request`, `xml.etree.ElementTree`, `csv`, `json`)
with short timeouts and graceful offline fallback to the latest documented 2026 baseline.
"""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List

from simulator.data_pipeline import CHINA_RAW_MACRO_SERIES, RawMacroSnapshot, raw_macro_to_env
from simulator.fred_gdelt_pipeline import load_cached_fred_panel, load_cached_gdelt_stream
from simulator.models import EnvironmentState

_UA = "StatePersonasSimulator/1.0 (+https://github.com/state-personas)"


def _fetch_text(url: str, timeout: float = 4.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _parse_fred_latest(csv_text: str) -> float | None:
    rows = list(csv.reader(io.StringIO(csv_text)))
    for row in reversed(rows[1:]):
        if len(row) >= 2 and row[1] not in ("", "."):
            try:
                return float(row[1])
            except ValueError:
                continue
    return None


def _parse_yahoo_hsi_drawdown(json_text: str) -> float | None:
    data = json.loads(json_text)
    result = data.get("chart", {}).get("result", [])
    if not result:
        return None
    closes = [c for c in result[0].get("indicators", {}).get("quote", [{}])[0].get("close", []) if isinstance(c, (int, float))]
    if len(closes) < 2:
        return None
    peak = max(closes)
    latest = closes[-1]
    if peak <= 0:
        return None
    return round(max(0.0, (peak - latest) / peak * 100.0), 2)


def fetch_live_macro_snapshot(include_yahoo: bool = False) -> Dict[str, Any]:
    """Fetch latest public macro series (real FRED + GDELT cache, optional Yahoo HSI drawdown).

    Falls back gracefully to latest documented snapshot (`CHN-2025B`) when offline/sandboxed.
    """
    base = CHINA_RAW_MACRO_SERIES["CHN-2025B"]
    live_vals: Dict[str, Any] = asdict(base)
    live_sources: List[str] = []
    fallback_fields: List[str] = []

    # 1. Real Official FRED Quarterly/Latest Macro Cache (populated by fred_gdelt_pipeline via HTTP/2 curl)
    fred_cache = load_cached_fred_panel()
    gdelt_cache = load_cached_gdelt_stream()
    gdelt_friction: float | None = None

    if fred_cache and fred_cache.get("series_status"):
        st = fred_cache["series_status"]
        if st.get("FEDFUNDS", {}).get("latest_value") is not None:
            fed = float(st["FEDFUNDS"]["latest_value"])
            live_vals["fed_rate_pct"] = round(fed, 2)
            live_sources.append(f"FRED FEDFUNDS ({fed:.2f}%, {st['FEDFUNDS']['last_date']})")
        else:
            fallback_fields.append("fed_rate_pct")

        if st.get("DEXCHUS", {}).get("latest_value") is not None:
            fx = float(st["DEXCHUS"]["latest_value"])
            live_sources.append(f"FRED USD/CNY ({fx:.3f}, {st['DEXCHUS']['last_date']})")

        if st.get("QCNPAM770A", {}).get("latest_value") is not None:
            cr = float(st["QCNPAM770A"]["latest_value"])
            live_sources.append(f"FRED/BIS 中国私人信贷/GDP ({cr:.1f}%)")

        # Pull latest available quarterly CN CPI from FRED if present
        qmap = fred_cache.get("quarterly", {})
        for qk in sorted(qmap.keys(), reverse=True):
            if "cn_cpi" in qmap[qk]:
                cpi_v = float(qmap[qk]["cn_cpi"])
                live_vals["cpi_pct"] = round(cpi_v, 2)
                live_sources.append(f"FRED/OECD CHN CPI ({cpi_v:.2f}%, {qk})")
                break
    else:
        # Direct lightweight FRED fallback when cache hasn't been initialized
        try:
            fed_csv = _fetch_text("https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS")
            fed = _parse_fred_latest(fed_csv)
            if fed is not None:
                live_vals["fed_rate_pct"] = round(fed, 2)
                live_sources.append(f"FRED FEDFUNDS ({fed:.2f}%)")
            else:
                fallback_fields.append("fed_rate_pct")
        except Exception:
            fallback_fields.append("fed_rate_pct")

    if gdelt_cache and gdelt_cache.get("event_count", 0) > 0:
        gdelt_friction = float(gdelt_cache["gdelt_friction_index"])
        live_vals["external_shock"] = round(0.55 * float(live_vals["external_shock"]) + 0.45 * gdelt_friction, 4)
        live_sources.append(
            f"GDELT 2.0 72h摩擦指数 ({gdelt_friction:.3f}, Gold={gdelt_cache['goldstein_mean']:+.2f}, n={gdelt_cache['event_count']})"
        )

    # 2. Hang Seng 2Y Peak-to-Trough Drawdown via Yahoo Finance Chart API (optional live network call)
    if include_yahoo or not fred_cache:
        try:
            hsi_json = _fetch_text("https://query1.finance.yahoo.com/v8/finance/chart/%5EHSI?range=2y&interval=1mo", timeout=2.0)
            dd = _parse_yahoo_hsi_drawdown(hsi_json)
            if dd is not None:
                live_vals["equity_drawdown_pct"] = dd
                live_sources.append(f"Yahoo HSI 2Y回撤 ({dd:.1f}%)")
            else:
                fallback_fields.append("equity_drawdown_pct")
        except Exception:
            fallback_fields.append("equity_drawdown_pct")

    snap = RawMacroSnapshot(**{k: live_vals[k] for k in RawMacroSnapshot.__dataclass_fields__})
    env = raw_macro_to_env(snap)

    return {
        "mode": "live_fred_gdelt" if (fred_cache or gdelt_cache) else ("live_partial" if live_sources else "cached_baseline"),
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "live_sources": live_sources,
        "fallback_fields": fallback_fields,
        "gdelt_friction_index": gdelt_friction,
        "raw_snapshot": asdict(snap),
        "normalized_env": asdict(env),
    }


def parse_event_text_to_shock(event_text: str) -> Dict[str, Any]:
    """Translate free-text news headline or Black Swan event into bounded shock deltas."""
    txt = (event_text or "").strip()
    low = txt.lower()

    # Intensity multiplier from linguistic amplifiers
    amp = 1.0
    if any(k in low for k in ("全面", "极限", "100%", "三位数", "突发", "彻底", "一级", "封锁", "catastrophic", "all-out", "total")):
        amp = 1.35
    elif any(k in low for k in ("温和", "小幅", "试探", "局部", "mild", "modest", "limited")):
        amp = 0.65

    tariff_shock = 0.0
    tech_embargo = 0.0
    geo_friction = 0.0
    truce_delta = 0.0
    gfc_delta = 0.0
    dom_delta = 0.0
    matched_tags: List[str] = []

    if any(k in low for k in ("关税", "贸易战", "301", "反倾销", "tariff", "trade war", "levy")):
        tariff_shock = min(100.0, 55.0 * amp)
        matched_tags.append("关税贸易冲击")

    if any(k in low for k in ("芯片", "半导体", "光刻机", "算力", "断供", "制裁", "实体清单", "chip", "semiconductor", "euv", "sanction", "embargo")):
        tech_embargo = min(100.0, 65.0 * amp)
        matched_tags.append("技术/算力断供(创伤红线敏感)")

    if any(k in low for k in ("台海", "台湾", "南海", "钓鱼岛", "主权", "军演", "封锁", "战争", "冲突", "导弹", "核", "前线", "俄乌", "中东", "霍尔木兹", "航运", "海峡", "taiwan", "south china sea", "blockade", "military", "war", "hormuz", "missile")):
        geo_friction = min(100.0, 75.0 * amp)
        matched_tags.append("主权与地缘安全红线")

    if any(k in low for k in ("休战", "降税", "协议", "免签", "缓和", "破冰", "解除", "松绑", "停火", "和谈", "truce", "rollback", "deal", "visa-free", "thaw", "ceasefire")):
        truce_delta = min(0.55, 0.35 * amp)
        matched_tags.append("外部缓和与谈判窗口")

    if any(k in low for k in ("加息", "缩表", "强美元", "外流", "贬值", "油价", "能源危机", "通胀", "飙升", "rate hike", "usd surge", "capital outflow", "oil shock", "inflation")):
        gfc_delta = min(0.45, 0.25 * amp)
        matched_tags.append("汇率/通胀与外部流动性压力")
    elif any(k in low for k in ("降息", "宽松", "rate cut", "qe", "dovish")):
        gfc_delta = -0.20
        matched_tags.append("外部流动性转向宽松")

    if any(k in low for k in ("失业", "通缩", "违约", "爆雷", "地方债", "消费萎缩", "地产危机", "衰退", "赤字", "滞胀", "unemployment", "deflation", "default", "recession")):
        dom_delta = min(55.0, 32.0 * amp)
        matched_tags.append("内部经济/就业与财政压力")
    elif any(k in low for k in ("特别国债", "降准", "财政发钱", "直达消费", "大刺激", "消费补贴", "救市", "stimulus", "fiscal relief")):
        dom_delta = -25.0
        matched_tags.append("对内财政减负/刺激托底")

    if not matched_tags:
        # Neutral generic shock if unrecognized text
        matched_tags.append("常规事件脉冲")

    ext_delta = round(min(0.65, 0.35 * (tariff_shock / 100.0) + 0.45 * (tech_embargo / 100.0) + 0.40 * (geo_friction / 100.0) - 0.30 * truce_delta), 4)
    trauma = tech_embargo >= 50.0 or geo_friction >= 70.0

    # Extract explicit percentages like "80%" if user specified one
    pct_match = re.search(r"(\d{2,3})\s*%", txt)
    if pct_match and (tariff_shock > 0 or tech_embargo > 0):
        pct_val = min(100.0, float(pct_match.group(1)))
        if tariff_shock > 0:
            tariff_shock = pct_val
        if tech_embargo > 0 and "芯片" in txt or "算力" in txt or "chip" in low:
            tech_embargo = max(tech_embargo, pct_val)
            trauma = tech_embargo >= 50.0 or geo_friction >= 70.0

    return {
        "event_text": txt,
        "matched_tags": matched_tags,
        "tariff_shock": round(tariff_shock, 1),
        "tech_embargo": round(tech_embargo, 1),
        "geopolitical_friction": round(geo_friction, 1),
        "domestic_stress_shock": round(dom_delta, 1),
        "global_demand_shift": round(-20.0 * (tariff_shock / 100.0) + (15.0 if truce_delta > 0 else 0.0), 1),
        "delta_external_shock": ext_delta,
        "delta_truce_window": round(truce_delta, 3),
        "delta_gfc": round(gfc_delta, 3),
        "trauma_trigger": trauma,
    }


SAMPLE_FALLBACK_HEADLINES: List[Dict[str, str]] = [
    {"title": "突发压力情景：美方拟进一步收紧AI算力芯片与半导体设备出口管制并加征60%关税", "source": "示例场景(离线)", "published": "样本情景"},
    {"title": "外部缓和情景：中美欧围绕新能源与关键矿产开展对话，部分关税与市场准入释放休战信号", "source": "示例场景(离线)", "published": "样本情景"},
    {"title": "内压紧缩情景：青年就业承压与地方财政化债延续，宏观聚焦通缩治理与特别国债刺激", "source": "示例场景(离线)", "published": "样本情景"},
    {"title": "汇率周期情景：美联储放缓降息叠加强美元预期，亚洲汇率与跨境资本防线承压", "source": "示例场景(离线)", "published": "样本情景"},
]


def fetch_live_news_headlines(limit: int = 8) -> Dict[str, Any]:
    """Fetch latest China macro/geopolitical news via Google News RSS & attach shock parsing."""
    rss_urls = [
        "https://news.google.com/rss/search?q=%E4%B8%AD%E5%9B%BD+%E7%BB%8F%E6%B5%8E+OR+%E5%85%B3%E7%A8%8E+OR+%E8%8A%AF%E7%89%87+OR+%E5%88%B6%E8%A3%81&hl=zh-CN&gl=CN&ceid=CN:zh-Hans",
        "https://news.google.com/rss/search?q=China+economy+OR+tariffs+OR+semiconductor&hl=en-US&gl=US&ceid=US:en",
    ]
    items: List[Dict[str, Any]] = []
    errors: List[str] = []

    for url in rss_urls:
        if len(items) >= limit:
            break
        try:
            xml_txt = _fetch_text(url, timeout=4.0)
            root = ET.fromstring(xml_txt)
            for item in root.findall(".//item"):
                if len(items) >= limit:
                    break
                title = (item.findtext("title") or "").strip()
                if not title:
                    continue
                pub = (item.findtext("pubDate") or "").strip()
                link = (item.findtext("link") or "").strip()
                src_el = item.find("source")
                source = src_el.text.strip() if src_el is not None and src_el.text else "Google News RSS"
                parsed = parse_event_text_to_shock(title)
                items.append(
                    {
                        "title": title,
                        "source": source,
                        "published": pub[:25],
                        "link": link,
                        "parsed_shock": parsed,
                    }
                )
        except Exception as exc:
            errors.append(str(exc))

    if items:
        return {
            "mode": "live_rss",
            "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "headlines": items,
        }

    # Honest fallback when network/sandbox blocks RSS
    fallback_items = [
        {
            **h,
            "link": "",
            "parsed_shock": parse_event_text_to_shock(h["title"]),
        }
        for h in SAMPLE_FALLBACK_HEADLINES[:limit]
    ]
    return {
        "mode": "offline_sample",
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "note": "当前环境无外网访问（本地 Mac 运行时将自动拉取真实 Google News RSS）；下方为可点击代入的典型情景新闻。",
        "headlines": fallback_items,
    }
