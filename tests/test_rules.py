"""Rule-based lean and indicator readings, from synthetic facts (no network)."""
from analyst import instruments, snapshot, trackers


def fact(v):
    return {"value": v, "display": f"{v:,.2f}", "label": ""}


def facts(**kw):
    return {k: fact(v) for k, v in kw.items()}


BULL = facts(price=105.0, vwap=100.0, ema9=104.0, ema21=101.0, change=1.2, sma20=95.0, sma50=90.0, atr5m=2.0)


def now(score):
    comps = [{"name": f"c{i}", "vote": v, "why": "", "basics": "b", "pro": "p"}
             for i, v in enumerate(([1] * score + [0] * 4)[:4] if score >= 0 else ([-1] * -score + [0] * 4)[:4])]
    return {"lean": "bullish" if score >= 2 else "bearish" if score <= -2 else "neutral", "score": score,
            "max_score": 4, "components": comps, "off_high": 0.0, "off_low": 0.0, "high_3h": 0.0,
            "high_3h_time": "12:00", "low_3h": 0.0, "low_3h_time": "12:00"}


def test_all_checks_bullish():
    s = snapshot.score(BULL, [("ctx1", "VIX", -1, 5.0, -8.0)])
    assert s["lean"] == "bullish" and s["score"] == 4 and s["max_score"] == 4 and s["confidence"] == "high"
    assert not s["mixed"]


def test_selloff_inside_a_green_day_reads_mixed():
    # Session still bullish (above VWAP, up on the day, daily uptrend), but the last hours are selling.
    s = snapshot.score(BULL, [], now(-4))
    assert s["session"]["lean"] == "bullish" and s["now"]["lean"] == "bearish"
    assert s["mixed"] and s["lean"] == "neutral" and s["confidence"] == "low"
    assert "Mixed" in s["mixed_note"]
    assert {c["group"] for c in s["components"]} == {"session", "now"}


def test_reads_that_agree_add_up():
    s = snapshot.score(BULL, [], now(3))
    assert s["lean"] == "bullish" and s["score"] == 6 and s["max_score"] == 7 and not s["mixed"]
    assert all(c["basics"] and c["pro"] for c in s["components"])
    assert "Two reads" in s["method"]


def test_dead_zone_ignores_noise():
    f = facts(price=100.1, vwap=100.0, ema9=100.0, ema21=100.05, change=0.01, sma20=100.0, sma50=100.0, atr5m=2.0)
    s = snapshot.score(f, [])
    assert s["score"] == 0 and s["lean"] == "neutral"


def test_context_vote_direction():
    s = snapshot.score(BULL, [("ctx1", "US Dollar Index", -1, 0.3, 0.8)])
    vix = [c for c in s["components"] if c["name"] == "US Dollar Index"][0]
    assert vix["vote"] == -1 and "headwind" in vix["why"]


def test_atr_tracker_prices_a_one_atr_stop():
    f = facts(price=20000.0, atr5m=35.0, atr_daily=500.0)
    r = {t["id"]: t for t in trackers.readings(f, instruments.get("MNQ"))}
    assert "$70 per contract" in r["atr14"]["reading"]


def test_every_tracker_explains_itself():
    for t in trackers.CATALOG:
        assert t["what"] and t["basics"] and t["pro"] and t["category"]
    assert sum(t["default"] for t in trackers.CATALOG) >= 3
