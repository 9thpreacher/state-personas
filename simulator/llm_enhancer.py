"""Optional, zero-dependency LLM Parser & Plain-Language Narrator (OpenAI-compatible / DeepSeek / Gemini / Ollama).

Architecture rule (strict separation of concerns):
  - The deterministic Python cybernetic engine ALWAYS computes the probabilities, 4D action vector,
    and red-line triggers from objective data & nation personality cards.
  - When an optional LLM API key is configured (via environment variables or per-request Web UI header/body),
    this module ONLY assists at the two natural-language boundaries:
      1. `llm_parse_event`: understands nuanced/complex free-text events into bounded numeric shock inputs.
      2. `llm_narrate_judgment`: translates the engine's exact computed numbers & personality card into
         tailored, jargon-free Chinese or English commentary tied directly to the user's specific scenario.
  - When unconfigured, offline, or timing out, every function returns None cleanly so the system falls back
    100% seamlessly to the zero-LLM local rule engine. API keys are NEVER written to disk or logged.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any, Dict, List, Optional

from simulator.engine import _clamp

VALID_ISOS = ("CHN", "USA", "RUS", "DEU", "JPN", "GBR", "IND", "SGP")


def resolve_llm_config(override: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, str]]:
    """Resolve optional OpenAI-compatible LLM credentials from explicit UI override or STATE_PERSONAS_LLM_KEY env."""
    ov = override or {}
    api_key = str(ov.get("api_key") or os.environ.get("STATE_PERSONAS_LLM_KEY") or "").strip()
    base_url = str(
        ov.get("base_url")
        or os.environ.get("STATE_PERSONAS_LLM_BASE_URL")
        or "https://api.openai.com/v1"
    ).strip().rstrip("/")
    model = str(
        ov.get("model")
        or os.environ.get("STATE_PERSONAS_LLM_MODEL")
        or "gpt-4o-mini"
    ).strip()

    is_local = ("127.0.0.1" in base_url or "localhost" in base_url) and bool(ov.get("base_url") or os.environ.get("STATE_PERSONAS_LLM_BASE_URL"))
    if not api_key and not is_local:
        return None
    return {"api_key": api_key or "ollama", "base_url": base_url, "model": model}


def _chat_json(system_prompt: str, user_prompt: str, cfg: Dict[str, str], timeout: float = 18.0) -> Optional[Dict[str, Any]]:
    """Call any OpenAI-compatible `/chat/completions` endpoint and extract a JSON object safely."""
    url = cfg["base_url"]
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"

    body = json.dumps(
        {
            "model": cfg["model"],
            "temperature": 0.25,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['api_key']}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        content = raw["choices"][0]["message"]["content"]
        # Extract JSON block cleanly even if wrapped in ```json ... ```
        m = re.search(r"\{.*\}", content, flags=re.S)
        if not m:
            return None
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def llm_parse_event(
    event_text: str,
    iso_hint: str,
    llm_cfg: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Use optional LLM to convert a nuanced event sentence into bounded numeric shock parameters."""
    cfg = resolve_llm_config(llm_cfg)
    if cfg is None:
        return None

    sys_p = (
        "You are a geopolitical shock quantifier. Convert the user's event description into strict JSON with keys:\n"
        "- iso_code: primary reacting nation from [CHN, USA, RUS, DEU, JPN, GBR, IND, SGP]\n"
        "- tariff_shock: 0..100\n"
        "- tech_embargo: 0..100 (high if core chips/sanctions/export bans hit the target)\n"
        "- geopolitical_friction: 0..100 (high if sovereignty, military blockade, war, or chokepoint crisis)\n"
        "- domestic_stress_shock: -30..55 (positive = inflation/debt/unemployment pain; negative = fiscal relief)\n"
        "- delta_truce_window: 0..0.55 (positive if de-escalation, ceasefire, tariff cut, or diplomatic off-ramp)\n"
        "- delta_gfc: -0.25..0.45 (positive = rate hike/currency drain/oil inflation; negative = rate cut/easing)\n"
        "- trauma_trigger: boolean (true ONLY if core sovereignty, security buffer, or existential tech/energy red-line is crossed)\n"
        "- matched_tags: list of 1-3 short tags\n"
        "Return ONLY valid JSON."
    )
    usr_p = f"Requested subject country hint: {iso_hint}\nEvent: {event_text}"
    obj = _chat_json(sys_p, usr_p, cfg, timeout=14.0)
    if not obj:
        return None

    iso = str(obj.get("iso_code", "CHN")).upper()
    if iso not in VALID_ISOS:
        iso = "CHN"
    tariff = round(_clamp(float(obj.get("tariff_shock", 0.0)), 0.0, 100.0), 1)
    tech = round(_clamp(float(obj.get("tech_embargo", 0.0)), 0.0, 100.0), 1)
    geo = round(_clamp(float(obj.get("geopolitical_friction", 0.0)), 0.0, 100.0), 1)
    dom = round(_clamp(float(obj.get("domestic_stress_shock", 0.0)), -30.0, 55.0), 1)
    truce = round(_clamp(float(obj.get("delta_truce_window", 0.0)), 0.0, 0.55), 3)
    gfc = round(_clamp(float(obj.get("delta_gfc", 0.0)), -0.25, 0.45), 3)
    trauma = bool(obj.get("trauma_trigger", False)) or tech >= 55.0 or geo >= 70.0
    ext_delta = round(_clamp(0.35 * (tariff / 100.0) + 0.45 * (tech / 100.0) + 0.40 * (geo / 100.0) - 0.30 * truce, -0.30, 0.65), 4)
    tags = obj.get("matched_tags")
    if not isinstance(tags, list) or not tags:
        tags = ["AI语义识别压力"]

    return {
        "iso_code": iso,
        "event_text": event_text,
        "matched_tags": [str(t)[:28] for t in tags[:3]],
        "tariff_shock": tariff,
        "tech_embargo": tech,
        "geopolitical_friction": geo,
        "domestic_stress_shock": dom,
        "global_demand_shift": round(-20.0 * (tariff / 100.0) + (15.0 if truce > 0.1 else 0.0), 1),
        "delta_external_shock": ext_delta,
        "delta_truce_window": truce,
        "delta_gfc": gfc,
        "trauma_trigger": trauma,
        "parsed_by": f"llm:{cfg['model']}",
    }


def llm_narrate_judgment(
    event_text: str,
    iso_code: str,
    lang: str,
    persona_info: Dict[str, str],
    base_prob: float,
    post_prob: float,
    base_4d: Dict[str, float],
    post_4d: Dict[str, float],
    trauma_active: bool,
    pressure_plain: List[Dict[str, str]],
    llm_cfg: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Use optional LLM to turn the engine's exact computed output into sharp, jargon-free commentary."""
    cfg = resolve_llm_config(llm_cfg)
    if cfg is None:
        return None

    lang_rule = (
        "Write strictly in natural, sharp, plain everyday Chinese (大白话). NEVER use acronyms or academic jargon like TPU, EPU, GPR, WUI, ESI, O_eff, N_eff, FRED, GDELT, ISTJ, ENTP, Brier, AUC."
        if lang == "zh"
        else "Write strictly in crisp, direct American non-fiction English (Malcolm Gladwell / Ray Dalio clarity). NEVER use acronyms or technical jargon like TPU, EPU, GPR, WUI, ESI, O_eff, N_eff, FRED, GDELT, ISTJ, ENTP, Brier, AUC."
    )
    sys_p = (
        "You are translating the exact output of a quantitative national-personality simulator into concrete, "
        "plain-language behavioral predictions. NEVER invent new probabilities; faithfully explain the numbers provided.\n"
        f"{lang_rule}\n"
        "Return ONLY valid JSON with keys:\n"
        "- headline_verdict: 1 punchy sentence naming the country, its plain personality archetype, and its #1 likely move\n"
        "- nerve_hit: 1-2 sentences explaining which exact psychological nerve or red-line this specific event struck\n"
        "- likely_actions: array of 2-3 specific, concrete actions tailored directly to this event\n"
        "- unlikely_actions: array of 2 specific things the country will likely NOT do here\n"
        "- plain_reasons: array of 3 crisp paragraphs: (1) current domestic footing, (2) why this personality reacts this way to THIS exact event, (3) 2-4 quarter turning point."
    )
    payload_summary = {
        "event": event_text,
        "country": iso_code,
        "personality_nickname": persona_info.get("nickname"),
        "personality_essence": persona_info.get("tagline"),
        "core_redline": persona_info.get("redline_plain"),
        "hardline_prob_before": round(base_prob, 3),
        "hardline_prob_after": round(post_prob, 3),
        "redline_crossed": trauma_active,
        "action_shifts_0_to_1": {
            "counterstrike": [round(base_4d["external_counterstrike"], 2), round(post_4d["external_counterstrike"], 2)],
            "industrial_mobilization": [round(base_4d["industrial_mobilization"], 2), round(post_4d["industrial_mobilization"], 2)],
            "domestic_control": [round(base_4d["domestic_control"], 2), round(post_4d["domestic_control"], 2)],
            "pragmatic_openness": [round(base_4d["tactical_openness"], 2), round(post_4d["tactical_openness"], 2)],
        },
        "current_pressures": pressure_plain,
    }
    obj = _chat_json(sys_p, json.dumps(payload_summary, ensure_ascii=False), cfg, timeout=18.0)
    if not obj:
        return None
    if not all(k in obj for k in ("headline_verdict", "nerve_hit", "likely_actions", "unlikely_actions", "plain_reasons")):
        return None
    if not isinstance(obj["likely_actions"], list) or not isinstance(obj["unlikely_actions"], list) or not isinstance(obj["plain_reasons"], list):
        return None
    return {
        "headline_verdict": str(obj["headline_verdict"]),
        "nerve_hit": str(obj["nerve_hit"]),
        "likely_actions": [str(x) for x in obj["likely_actions"][:3]],
        "unlikely_actions": [str(x) for x in obj["unlikely_actions"][:2]],
        "plain_reasons": [str(x) for x in obj["plain_reasons"][:3]],
        "narrated_by": f"llm:{cfg['model']}",
    }
