"""The fact-check that stands between Claude and the reader."""
from analyst import synth

FACTS = {
    "price": {"id": "price", "label": "NQ last price", "value": 29391.25, "display": "29,391.25"},
    "vwap": {"id": "vwap", "label": "Session VWAP", "value": 29706.93, "display": "29,706.93"},
    "ctx1": {"id": "ctx1", "label": "VIX change vs prior close", "value": 21.39, "display": "+21.39%"},
    "news1": {"id": "news1", "label": "Headline", "value": '"Tech selloff deepens" (MarketWatch)',
              "display": '"Tech selloff deepens" (MarketWatch)'},
}


def brief(**overrides):
    raw = {"lean": "bearish", "confidence": "medium",
           "headline": "NQ trades at 29,391.25, under VWAP", "headline_facts": ["price", "vwap"],
           "lean_rationale": {"text": "Price sits below VWAP 29,706.93.", "facts": ["vwap"]},
           "what_would_change": {"text": "A reclaim of VWAP would flip it.", "facts": ["vwap"]},
           "headline_overview": {"text": "Tech is under pressure.", "facts": ["news1"]},
           "items": []}
    raw.update(overrides)
    return raw


def test_valid_statements_survive():
    r = synth.check(brief(items=[{"kind": "context", "text": "VIX jumped 21.39%", "facts": ["ctx1"]}]), FACTS)
    assert r["dropped"] == []
    assert r["brief"]["headline"] and len(r["brief"]["items"]) == 1
    assert {"lean_rationale", "what_would_change", "headline_overview"} <= set(r["brief"])


def test_invented_number_is_dropped():
    item = {"kind": "bear_case", "text": "Below 29,706.93 the target is 29,000", "facts": ["vwap"]}
    r = synth.check(brief(items=[item]), FACTS)
    assert r["brief"]["items"] == []
    assert "29000" in r["dropped"][0]["reason"]


def test_uncited_and_unknown_facts_are_dropped():
    items = [{"kind": "context", "text": "Earnings were weak", "facts": []},
             {"kind": "level", "text": "VWAP is the pivot", "facts": ["vwap", "made_up"]}]
    r = synth.check(brief(items=items), FACTS)
    assert r["brief"]["items"] == []
    reasons = " ".join(d["reason"] for d in r["dropped"])
    assert "no facts cited" in reasons and "unknown facts" in reasons


def test_rounding_of_a_cited_number_is_allowed():
    ok, _ = synth.validate("Price near 29,391", ["price"], FACTS)
    assert ok


def test_number_from_an_uncited_fact_is_not_allowed():
    ok, why = synth.validate("VIX up 21.39%", ["price"], FACTS)
    assert not ok and "21.39" in why


def test_no_headlines_overview_needs_no_citation_but_cannot_carry_numbers():
    r = synth.check(brief(headline_overview={"text": "No relevant headlines.", "facts": []}), FACTS)
    assert r["brief"]["headline_overview"]["text"] == "No relevant headlines."
    r = synth.check(brief(headline_overview={"text": "Stocks fell 3% on the news.", "facts": []}), FACTS)
    assert "headline_overview" not in r["brief"]


def test_bad_headline_is_removed_not_rewritten():
    r = synth.check(brief(headline="NQ will hit 31,000"), FACTS)
    assert r["brief"]["headline"] is None
