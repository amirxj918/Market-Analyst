"""AI synthesis: Claude reads the fact sheet and writes the analyst brief.

Purity guard: every statement must cite fact ids, and every number it quotes must appear in
one of the facts it cites. Statements that fail the check are dropped before you see them.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import anthropic

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM = """You are an intraday market analyst covering futures, stocks, crypto and forex. Readers range from beginners to experienced traders, so write plainly \
and define jargon in a few words the first time you use it.

You receive a fact sheet produced by code. Hard rules:
- Use only the facts given. Do not add outside knowledge about prices, levels, events or news.
- Every item must list the ids of the facts it relies on in "facts".
- Never compute or quote a number that is not in the display value of a fact you cite. If you \
need a distance or a level, cite the fact that already contains it.
- Headlines are raw titles. Do not infer details beyond what the title says.
- Talk in conditions and probabilities ("if price holds below VWAP..."), never certainty. No \
position sizes and no instructions to buy or sell.
- If the data is stale (market closed or delayed), say so in the headline.
- The rules lean runs on two clocks (rule_score): the session (since the 6 p.m. ET open for futures, the 9:30 open for stocks), and the last 1-3 hours (now_read). If they disagree, or pullback is present, say so up front. Never call the market bullish just because the day is green while the last hour is selling off, or the reverse.

Write:
- a one-line headline;
- "lean_rationale": 2-3 sentences on why you lean the way you do, naming the strongest evidence on \
each side;
- "what_would_change": one sentence naming the specific level or event that would flip your lean;
- "where_next": 2-3 sentences on where price is most likely to go before the 4 p.m. close and the main \
alternative, built from the forward-looking facts: day_type, day_type_hist, range_rest, odds*, fvg*, \
structure and pat*. Quote the historical odds exactly as written. A pattern whose fact says "no proven \
edge", "too few cases" or "worse than chance" is context, not a signal - say so if you mention it;
- "headline_overview": 1-2 sentences a reader in a hurry can skim, summarizing what the headline facts \
(news*) are saying and whether they matter for this instrument. Cite the headlines. If there are no \
headline facts, write "No relevant headlines." with an empty facts list;
- 3-6 "context" items on what is driving the market now; one "bull_case" and one "bear_case" scenario \
tied to specific levels; "risk" items for upcoming events or warning flags; and 2-4 "level" items \
naming the levels that matter most today."""

_CITED = {"type": "object", "properties": {"text": {"type": "string"},
                                           "facts": {"type": "array", "items": {"type": "string"}}},
          "required": ["text", "facts"], "additionalProperties": False}

SCHEMA = {
    "type": "object",
    "properties": {
        "lean": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "headline": {"type": "string"},
        "headline_facts": {"type": "array", "items": {"type": "string"}},
        "lean_rationale": _CITED,
        "what_would_change": _CITED,
        "where_next": _CITED,
        "headline_overview": _CITED,
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["context", "bull_case", "bear_case", "risk", "level"]},
                    "text": {"type": "string"},
                    "facts": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["kind", "text", "facts"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["lean", "confidence", "headline", "headline_facts", "lean_rationale", "what_would_change",
                 "where_next", "headline_overview", "items"],
    "additionalProperties": False,
}

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> List[float]:
    out = []
    for tok in _NUM.findall(text):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            pass
    return out


def _allowed_numbers(fact_ids: List[str], facts: Dict) -> List[float]:
    allowed = []
    for fid in fact_ids:
        f = facts.get(fid)
        if f:
            allowed += _numbers(f["display"]) + _numbers(f["label"])
            if isinstance(f["value"], (int, float)):
                allowed.append(abs(float(f["value"])))
    return allowed


def _number_ok(n: float, allowed: List[float]) -> bool:
    # Tolerate rounding (29,391.25 quoted as 29,391) but nothing beyond that.
    return any(abs(n - a) <= max(1.0, abs(a) * 0.0005) if a >= 100 else abs(n - a) <= 0.011 for a in allowed)


def validate(text: str, fact_ids: List[str], facts: Dict) -> Tuple[bool, str]:
    unknown = [f for f in fact_ids if f not in facts]
    if not fact_ids:
        return False, "no facts cited"
    if unknown:
        return False, f"cites unknown facts {unknown}"
    allowed = _allowed_numbers(fact_ids, facts)
    bad = [n for n in _numbers(text) if not _number_ok(n, allowed)]
    if bad:
        return False, f"numbers not in cited facts: {bad}"
    return True, ""


def augmented_facts(snap: Dict, now: datetime) -> Dict:
    """Snapshot facts plus warning flags and the session clock, so those are citable too."""
    facts = dict(snap["facts"])
    for n, fl in enumerate(snap["flags"], 1):
        facts[f"flag{n}"] = {"id": f"flag{n}", "label": f"Warning flag ({fl['severity']})",
                             "value": fl["text"], "display": fl["text"]}
    flat = now.replace(hour=16, minute=10, second=0, microsecond=0)
    mins = int((flat - now).total_seconds() // 60)
    if 0 <= mins <= 22 * 60:
        txt = f"{mins} min until the 4:10 p.m. ET flat deadline"
    else:
        txt = "Past today's 4:10 p.m. ET flat deadline"
    facts["clock"] = {"id": "clock", "label": "Session clock", "value": txt, "display": txt}
    facts["data_age"] = {"id": "data_age", "label": "Data freshness",
                         "value": snap["data_age_min"],
                         "display": f"Latest bar {snap['data_as_of']} ET, {snap['data_age_min']} min old"}
    return facts


def _fact_sheet(snap: Dict, facts: Dict, now: datetime) -> str:
    sheet = {
        "instrument": f"{snap['symbol']} ({snap['name']})",
        "now_et": now.strftime("%a %Y-%m-%d %H:%M"),
        "facts": [{"id": f["id"], "label": f["label"], "value": f["display"]} for f in facts.values()],
        "rule_components": [{"name": c["name"], "vote": c["vote"], "why": c["why"], "facts": c["facts"]}
                            for c in snap["signal"]["components"]],
    }
    return json.dumps(sheet, indent=1)


def synthesize(snap: Dict, now: datetime, model: str = DEFAULT_MODEL, api_key: Optional[str] = None) -> Dict:
    """Returns {"ok": bool, "brief": {...}, "dropped": [...], "error": str}."""
    facts = augmented_facts(snap, now)
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    try:
        resp = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": "Fact sheet:\n" + _fact_sheet(snap, facts, now)}],
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError:
        return {"ok": False, "error": "Anthropic API key missing or invalid (set ANTHROPIC_API_KEY)."}
    except anthropic.RateLimitError:
        return {"ok": False, "error": "Anthropic rate limit hit; try again shortly."}
    except anthropic.APIStatusError as e:
        return {"ok": False, "error": f"Anthropic API error {e.status_code}: {e.message}"}
    except anthropic.APIConnectionError:
        return {"ok": False, "error": "Could not reach the Anthropic API."}
    except TypeError:  # raised when no credentials are configured at all
        return {"ok": False, "error": "No Anthropic API key found. Set ANTHROPIC_API_KEY (see README)."}

    if resp.stop_reason == "refusal":
        return {"ok": False, "error": "Model declined to write this brief."}
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return {"ok": False, "error": f"Unparseable model output (stop_reason={resp.stop_reason})."}
    return {"ok": True, **check(raw, facts), "model": resp.model}


def check(raw: Dict, facts: Dict) -> Dict:
    """Apply the purity guard to a raw model brief."""
    dropped = []
    ok, why = validate(raw["headline"], raw["headline_facts"], facts)
    headline = raw["headline"] if ok else None
    if not ok:
        dropped.append({"text": raw["headline"], "reason": why})
    items = []
    for it in raw["items"]:
        ok, why = validate(it["text"], it["facts"], facts)
        if ok:
            items.append(it)
        else:
            dropped.append({"text": it["text"], "reason": why})
    sections = {}
    for key in ("lean_rationale", "what_would_change", "where_next", "headline_overview"):
        sec = raw.get(key) or {"text": "", "facts": []}
        ok, why = validate(sec["text"], sec["facts"], facts)
        # "No relevant headlines." needs no citation, but it still may not carry numbers.
        if not ok and key == "headline_overview" and not sec["facts"] and not _numbers(sec["text"]):
            ok = True
        if ok and sec["text"]:
            sections[key] = sec
        elif sec["text"]:
            dropped.append({"text": sec["text"], "reason": why})
    brief = {"lean": raw["lean"], "confidence": raw["confidence"], "headline": headline, "items": items,
             **sections}
    return {"brief": brief, "dropped": dropped}
