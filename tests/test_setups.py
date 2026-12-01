"""VWAP pullback signal and backtest mechanics, on synthetic bars (no network)."""
from datetime import datetime, timedelta

import pandas as pd
import pytest

from analyst import backtest, instruments, setups
from analyst.collectors import ET

MNQ = instruments.get("MNQ")


def bars(rows, start):
    idx = [start + timedelta(minutes=k) for k in range(len(rows))]
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex(idx))


def uptrend_then_dip():
    """Heavy volume at 100 pins VWAP near 100; price trends at 103-108, then dips to VWAP."""
    anchor = bars([(100, 100.5, 99.5, 100, 1_000_000)], datetime(2026, 10, 19, 18, 0, tzinfo=ET))
    rows, px = [], 103.0
    for _ in range(25):
        rows.append((px, px + 0.6, px - 0.4, px + 0.2, 10))
        px += 0.2
    rows.append((104.0, 104.2, 100.1, 104.1, 10))     # dips to VWAP, closes green above it
    session = bars(rows, datetime(2026, 10, 20, 9, 45, tzinfo=ET))
    return pd.concat([anchor, session])


def test_vwap_pullback_triggers_long():
    d = setups.prepare(uptrend_then_dip())
    assert d["vwap"].iloc[-1] == pytest.approx(100.0, abs=0.01)
    assert d["bias"].iloc[-1] == 1 and d["trigger"].iloc[-1] == 1
    assert d["trigger"].iloc[:-1].sum() == 0


def test_no_trigger_before_945_or_without_trend():
    df = uptrend_then_dip()
    df.index = df.index - pd.Timedelta(minutes=30)          # session now 9:15-9:41
    assert setups.prepare(df)["trigger"].sum() == 0
    flat = bars([(100, 100.5, 99.5, 100, 100)] * 30, datetime(2026, 10, 20, 10, 0, tzinfo=ET))
    assert setups.prepare(flat)["trigger"].sum() == 0


def test_levels_use_wider_of_swing_and_atr_and_skip_when_too_big():
    p = setups.Params()
    lv = setups.levels(MNQ, 1, 29000.0, 28990.0, 10.0, p)    # swing 10.5 pts vs ATR stop 15
    assert lv["stop_points"] == 15 and lv["stop_from"] == "atr"
    assert lv["stop"] == 28985 and lv["target"] == 29022.5 and lv["contracts"] == 3
    lv = setups.levels(MNQ, -1, 29000.0, 29030.0, 10.0, p)   # swing 30.5 pts wins
    assert lv["stop_points"] == 30.5 and lv["stop"] == 29030.5 and lv["contracts"] == 1
    assert setups.levels(MNQ, 1, 29000.0, 28940.0, 10.0, p) is None   # 60.5 pts = $121 > $100


def prepared(rows, start=datetime(2026, 10, 20, 10, 0, tzinfo=ET)):
    """Rows: (open, high, low, close, trigger). Swing/ATR fixed so every stop is 15 pts."""
    d = bars([(o, h, l, c, 1) for o, h, l, c, _ in rows], start)
    d["tday"] = d.index[0].date()
    d["trigger"] = [t for *_, t in rows]
    d["atr"] = 10.0
    d["swing_low"] = d["Low"]
    d["swing_high"] = d["High"]
    return d


def test_resolve_counts_stop_when_both_hit_in_one_bar():
    d = prepared([(100, 101, 99, 100, 0), (100, 130, 80, 100, 0)])
    r = backtest.resolve(d, 1, 1, 100.0, 85.0, 122.5, MNQ)
    assert r["how"] == "stop" and r["exit"] == 84.75


def test_resolve_flat_time():
    d = prepared([(100, 101, 99, 100, 0)] * 3, start=datetime(2026, 10, 20, 15, 54, tzinfo=ET))
    assert backtest.resolve(d, 0, 1, 100.0, 85.0, 122.5, MNQ)["how"] == "flat time"


def losing_longs(n):
    """n long triggers 8 minutes apart, each stopped out on the bar after entry."""
    rows = []
    for _ in range(n):
        rows += [(1000, 1001, 999, 1000, 1), (1000, 1001, 900, 950, 0)] + [(950, 951, 949, 950, 0)] * 6
    return prepared(rows)


def test_run_takes_a_break_after_three_losses_in_a_row(monkeypatch):
    d = losing_longs(6)                       # triggers at minutes 0, 8, 16, 24, 32, 40
    monkeypatch.setattr(backtest, "prepare", lambda df, p: d)
    r = backtest.run(MNQ, d, rules=backtest.DayRules(cooldown_min=0, daily_loss=10_000))   # isolate the break
    taken = [t["entry_time"].minute for t in r["trades"]]
    assert taken == [1, 9, 17, 41]            # 24 and 32 fall inside the 15-minute break
    assert all(t["how"] == "stop" for t in r["trades"]) and r["trades"][0]["contracts"] == 3
    assert r["summary"]["breaks"] == 1
    assert len(backtest.run(MNQ, d, rules=None)["trades"]) == 6


def test_run_stops_at_the_trade_cap(monkeypatch):
    d = losing_longs(4)
    monkeypatch.setattr(backtest, "prepare", lambda df, p: d)
    r = backtest.run(MNQ, d, rules=backtest.DayRules(cooldown_min=0, max_trades=2, loss_streak=99))
    assert len(r["trades"]) == 2 and r["summary"]["rule_stops"] == {"max trades": 1}

