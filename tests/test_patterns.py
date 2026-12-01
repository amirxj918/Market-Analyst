"""Pattern detectors, the edge race and the forward-looking tables, on hand-built bars."""
from datetime import timedelta

import numpy as np
import pandas as pd

from analyst import edge, patterns
from analyst.collectors import ET


def bars(rows, start="2026-10-20 09:30"):
    t0 = pd.Timestamp(start, tz=ET)
    idx = [t0 + timedelta(minutes=5 * i) for i in range(len(rows))]
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=pd.DatetimeIndex(idx)).assign(Volume=100)


FLAT = [(100, 100.5, 99.5, 100)] * 20


def kinds(found, kind):
    return [e for e in found["events"] if e["kind"] == kind]


def test_bullish_fvg_forms_and_is_retested():
    rows = FLAT + [(100, 100.5, 99.6, 100.2),      # bar 1: high 100.5
                   (100.2, 103.2, 100.1, 103.0),    # displacement
                   (103.0, 104.0, 101.5, 103.8),    # bar 3: low 101.5 > 100.5 -> gap 100.5-101.5
                   (103.8, 104.0, 102.5, 103.0),
                   (103.0, 103.1, 101.3, 101.6)]    # trades into the gap, closes inside -> retest
    d = patterns.prepare(bars(rows))
    found = patterns.detect(d, equity=False)
    formed, retest = kinds(found, "fvg_formed"), kinds(found, "fvg_retest")
    assert formed and formed[0]["dir"] == 1 and formed[0]["zone"] == (100.5, 101.5)
    assert retest and retest[0]["i"] == len(rows) - 1
    live = patterns.live(d, found)
    assert live["open_fvgs"][0]["tested"] and 0 < live["open_fvgs"][0]["filled"] < 1


def test_sweep_of_prior_session_high():
    day1 = bars([(100, 101, 99, 100)] * 12, "2026-10-20 09:30")
    day2 = bars([(100, 100.5, 99.5, 100)] * 4 + [(100, 101.6, 99.8, 100.4)] + [(100.4, 100.6, 99.9, 100)] * 3,
                "2026-10-21 09:30")
    d = patterns.prepare(pd.concat([day1, day2]))
    sweeps = kinds(patterns.detect(d, equity=False), "sweep_key")
    assert len(sweeps) == 1 and sweeps[0]["dir"] == -1 and sweeps[0]["level_name"] == "prior_high"


def test_downtrend_then_change_of_character():
    path = [110, 108, 109, 106, 104, 105, 107, 105, 102, 100, 101, 103, 101, 98, 96, 97, 99, 101, 104, 107, 109, 111, 112]
    rows = [(p, p + 0.6, p - 0.6, p) for p in np.repeat(path, 1).astype(float)]
    found = patterns.detect(patterns.prepare(bars(FLAT + rows)), equity=False)
    breaks = [(e["kind"], e["dir"]) for e in found["events"] if e["kind"] in ("bos", "choch")]
    assert ("bos", -1) in breaks
    assert ("choch", 1) in breaks
    assert breaks.index(("choch", 1)) > breaks.index(("bos", -1))


def test_race_win_loss_and_timeout():
    rows = FLAT + [(100, 100.2, 99.9, 100), (100, 101.6, 99.9, 101.5)]
    d = patterns.prepare(bars(rows))
    b = edge.Bars(d)
    i = len(FLAT)
    assert edge.race(b, i, 1)[0] == 1          # +1 ATR reached first
    assert edge.race(b, i, -1)[0] == -1        # short loses the same race
    d2 = patterns.prepare(bars(FLAT + [(100, 100.1, 99.9, 100)] * 13))
    assert edge.race(edge.Bars(d2), len(FLAT), 1)[0] == 0


def test_wilson_interval():
    lo, hi = edge.wilson(56, 100)
    assert 0.45 < lo < 0.47 and 0.65 < hi < 0.66
    assert edge.wilson(0, 0) == (0.0, 1.0)


def test_touch_odds_and_remaining_move():
    table = {"excursions": {"11:00": {"up": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                                      "down": [0.05] * 10}}}
    o = edge.touch_odds(table, "11:05", 250.0, 500.0)      # 0.5 daily ATR above, nearest slot within 15 min
    assert o["p"] == 0.6 and o["n"] == 10
    assert edge.touch_odds(table, "11:00", -100.0, 500.0)["p"] == 0.0
    rm = edge.remaining_move(table, "11:00", 500.0)
    assert round(rm["up_median"]) == 275 and round(rm["down_median"]) == 25
    assert edge.touch_odds(table, "14:00", 10.0, 500.0) is None


def test_day_type_reads():
    up = [(100 + i * 0.5, 100.4 + i * 0.5, 99.8 + i * 0.5, 100.3 + i * 0.5) for i in range(40)]
    d = patterns.prepare(bars(up, "2026-10-20 08:00"))
    assert edge.day_type(d)["type"] == "trend_up"
    chop = [(100, 100.6, 99.4, 100.4 if i % 2 else 99.6) for i in range(40)]
    d = patterns.prepare(bars(chop, "2026-10-20 08:00"))
    assert edge.day_type(d)["type"] == "rotational"



def from_closes(closes):
    rows, prev = [], closes[0]
    for c in closes:
        rows.append((prev, max(prev, c) + 0.3, min(prev, c) - 0.3, c))
        prev = c
    return bars(rows)


def test_right_now_read_catches_a_selloff_in_an_up_day():
    from analyst import momentum
    # Rally all morning, then lower highs and lower lows for two hours: still far above VWAP.
    closes = list(np.linspace(100, 160, 30))
    lvl = 160.0
    for _ in range(6):                      # each leg: drop 6, bounce 3 -> lower highs, lower lows
        closes += list(np.linspace(lvl, lvl - 6, 4))[1:] + list(np.linspace(lvl - 6, lvl - 3, 3))[1:]
        lvl -= 3
    d = patterns.prepare(from_closes(closes))
    r = momentum.read(d)
    assert r["lean"] == "bearish" and r["score"] <= -3, r
    assert d["Close"].iat[-1] > d["vwap"].iat[-1]          # the session anchor still says bullish
    assert r["off_high"] > 0 and r["high_3h"] >= 159


def test_read_events_count_turns_not_bars():
    from analyst import momentum
    d = patterns.prepare(from_closes(list(np.linspace(100, 160, 40))))
    ev = momentum.read_events(d)
    assert len(ev["now"]) == 1 and ev["now"][0]["dir"] == 1
