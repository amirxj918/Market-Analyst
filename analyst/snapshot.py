"""Turns raw data into a list of citable facts plus a rule-based market lean.

The lean here is pure arithmetic; the AI layer can explain it but never changes these numbers.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from typing import Dict, List, Optional

from . import collectors as col
from . import indicators as ind
from . import edge as edge_mod
from . import momentum
from . import outlook as outlook_mod
from . import patterns as pat
from . import trackers
from .instruments import Instrument, context_for, infer_tick, news_terms


CHART_DAYS = 3
_FRAMES: Dict[str, tuple] = {}   # symbol -> (prepared 5-min bars, bars on the chart) from the last build


def last_frame(symbol: str):
    return _FRAMES.get(symbol)


def _decimals(tick: float) -> int:
    return max(0, -Decimal(str(tick)).normalize().as_tuple().exponent)


class Facts:
    def __init__(self, inst: Instrument):
        self.dp = _decimals(inst.tick_size)
        self.items: Dict[str, Dict] = {}

    def add(self, fid: str, label: str, value, kind: str = "price", source: str = "Yahoo Finance (delayed)"):
        if value is None:
            return
        if kind == "price":
            display = f"{value:,.{self.dp}f}"
        elif kind == "pct":
            display = f"{value:+.2f}%"
        elif kind == "num":
            display = f"{value:,.2f}"
        else:
            display = str(value)
        self.items[fid] = {"id": fid, "label": label, "value": value, "display": display, "source": source}


def build(inst: Instrument, now: Optional[datetime] = None) -> Dict:
    now = now or datetime.now(col.ET)
    df5 = col.bars(inst.data_ticker, "5d", "5m")
    if df5.empty:
        raise RuntimeError(f"No price data for {inst.symbol} ({inst.data_ticker})")
    if inst.tick_size <= 0:   # a searched ticker: no contract spec, so take the price precision from the price
        inst = replace(inst, tick_size=infer_tick(float(df5["Close"].iloc[-1]), inst.asset_class))
    dfd = col.bars(inst.data_ticker, "1y", "1d")
    rth = inst.asset_class in ("equity", "stock")   # opening range (and overnight range for index futures)
    d5 = pat.prepare(df5)   # VWAP, ATR, EMAs and session levels, computed once for every module below
    i = ind.intraday(d5, rth=rth)
    d = ind.daily(dfd)

    f = Facts(inst)
    f.add("price", f"{inst.symbol} last price", i["last_price"])
    f.add("change", "Change vs prior session close", i["change_pct"], "pct")
    f.add("vwap", "Session VWAP", i["vwap"])
    f.add("session_high", "Session high", i["session_high"])
    f.add("session_low", "Session low", i["session_low"])
    f.add("prior_high", "Prior session high", i["prior_high"])
    f.add("prior_low", "Prior session low", i["prior_low"])
    f.add("prior_close", "Prior session close", i["prior_close"])
    if rth:
        f.add("overnight_high", "Overnight high (before 9:30 ET)", i.get("overnight_high"))
        f.add("overnight_low", "Overnight low (before 9:30 ET)", i.get("overnight_low"))
        f.add("or_high", "Opening range high (9:30-10:00 ET)", i.get("opening_range_high"))
        f.add("or_low", "Opening range low (9:30-10:00 ET)", i.get("opening_range_low"))
    f.add("ema9", "EMA 9 (5-min)", i["ema9"])
    f.add("ema20", "EMA 20 (5-min)", i["ema20"])
    f.add("ema21", "EMA 21 (5-min)", i["ema21"])
    f.add("macd", "MACD line (12,26, 5-min)", i["macd"], "num")
    f.add("macd_signal", "MACD signal line (9, 5-min)", i["macd_signal"], "num")
    f.add("macd_hist", "MACD histogram (5-min)", i["macd_hist"], "num")
    f.add("bb_upper", "Upper Bollinger Band (20,2, 5-min)", i["bb_upper"])
    f.add("bb_lower", "Lower Bollinger Band (20,2, 5-min)", i["bb_lower"])
    f.add("bb_pctb", "Bollinger %B (0 = lower band, 1 = upper band)", i["bb_pctb"], "num")
    f.add("rsi", "RSI 14 (5-min)", i["rsi14"], "num")
    f.add("atr5m", "ATR 14 (5-min)", i["atr14_5m"])
    f.add("rvol", "Relative volume, last 30 min vs prior sessions (x)", i["rel_volume_30m"], "num")
    f.add("sma20", "20-day SMA", d["sma20"])
    f.add("sma50", "50-day SMA", d["sma50"])
    f.add("sma200", "200-day SMA", d["sma200"])
    f.add("atr_daily", "ATR 14 (daily)", d["atr14_daily"])
    f.add("change_5d", "5-day change", d["change_5d_pct"], "pct")

    # Distances are computed here so the AI never has to do arithmetic on its own.
    p = i["last_price"]
    for key in ("vwap", "prior_high", "prior_low", "prior_close", "overnight_high", "overnight_low",
                "or_high", "or_low", "session_high", "session_low", "sma20", "sma50", "sma200", "ema20"):
        if key in f.items:
            f.add(f"{key}_dist", f"Price minus {f.items[key]['label']} (points)", p - f.items[key]["value"])

    ctx_votes = []
    for n, (tkr, label, effect, thr) in enumerate(context_for(inst), 1):
        c = ind.context_change(col.bars(tkr, "5d", "5m"))
        if not c:
            continue
        fid = f"ctx{n}"
        f.add(fid, f"{label} change vs prior close", c["change_pct"], "pct")
        f.add(f"{fid}_level", f"{label} level", c["last"], "num")
        ctx_votes.append((fid, label, effect, thr, c["change_pct"]))

    up = col.upcoming_events(inst.currencies, now, hours=24)
    for n, e in enumerate(up[:6], 1):
        mins = int((e["when"] - now).total_seconds() // 60)
        f.add(f"evt{n}", f"Upcoming {e['impact']}-impact event ({e['country']})",
              f"{e['title']} at {e['when']:%a %H:%M} ET (in {mins} min); forecast {e.get('forecast') or 'n/a'}, "
              f"previous {e.get('previous') or 'n/a'}", "text", "ForexFactory calendar")
    for n, e in enumerate(col.recent_events(inst.currencies, now)[:4], 1):
        f.add(f"past{n}", f"High-impact event already released ({e['country']})",
              f"{e['title']} at {e['when']:%a %H:%M} ET; forecast {e.get('forecast') or 'n/a'}, "
              f"previous {e.get('previous') or 'n/a'}", "text", "ForexFactory calendar")
    for n, h in enumerate(col.headlines(*news_terms(inst)), 1):
        if "error" in h:
            continue
        pub = datetime.fromisoformat(h["published"]).astimezone(col.ET)
        f.add(f"news{n}", "Headline", f"\"{h['title']}\" ({h['source']}, {pub:%a %H:%M} ET)", "text", h["link"])

    # ---- price action and the forward look (patterns.py, edge.py, outlook.py) ----
    found = pat.detect(d5, equity=rth, tick=inst.tick_size)
    live = pat.live(d5, found)
    try:
        hist = edge_mod.load(inst)
    except Exception:
        hist = None
    now_read = momentum.read(d5, f.dp)
    _now_facts(f, now_read)
    look = outlook_mod.build(inst, d5, live, hist, f.items, f.dp, now_read) if hist else None
    if look:
        _outlook_facts(f, look, live, inst)

    signal = score(f.items, ctx_votes, now_read)
    if hist and hist.get("reads"):
        signal["track"] = hist["reads"]
        m = hist["reads"].get("mixed") or {}
        if signal["mixed"] and m.get("win_rate") is not None:
            signal["mixed_note"] = (
                f"Mixed: the session is {signal['session']['lean']} but the last hour or two is "
                f"{signal['now']['lean']}. On {inst.symbol} history, siding with the session in this standoff won "
                f"{m['win_rate']:.0%} of {m['decided']} one-hour races vs {m['baseline']:.0%} by chance "
                f"({outlook_mod.VERDICT_TEXT[m['verdict']]}). Size down or wait for the two to line up.")
    flags = _flags(f.items, i, up, now)
    if any(fl["severity"] == "high" and fl["type"] == "event" for fl in flags):
        signal["confidence"] = "low"
        signal["note"] = "Agreement capped at low: high-impact event inside 30 minutes."
    f.add("rule_score", "Rule-based lean score", f"{signal['score']:+d} of {signal['max_score']} "
          f"({'mixed' if signal['mixed'] else signal['lean']}, {signal['confidence']} agreement; session "
          f"{signal['session']['lean']} {signal['session']['score']:+d}, right now {signal['now']['lean']} "
          f"{signal['now']['score']:+d})", "text", "analyst rules")

    as_of = i["last_bar_time"]
    days = sorted(d5["tday"].unique())[-CHART_DAYS:]
    sess = d5[d5["tday"].isin(days)]          # the chart can scroll back a few sessions
    _FRAMES[inst.symbol] = (d5, len(sess))     # indicators compute on the same bars (gui.study_data)
    return {
        "symbol": inst.symbol,
        "name": inst.name,
        "generated_at": now.isoformat(timespec="seconds"),
        "data_as_of": as_of.isoformat(timespec="minutes"),
        "data_age_min": round((now - as_of).total_seconds() / 60),
        "facts": f.items,
        "series": {"t": [int(t.timestamp() * 1000) for t in sess.index],
                   **{k.lower(): [float(x) for x in sess[k]] for k in ("Open", "High", "Low", "Close", "Volume")},
                   "vwap": [float(v) for v in sess["vwap"]] if i["vwap"] is not None else [],
                   "session_start": int((sess["tday"] == i["session_date"]).to_numpy().argmax())},
        "signal": signal,
        "trackers": trackers.readings(f.items, inst),
        "outlook": look,
        "levels": look["levels"] if look else [
            {"name": name, "level": f.items[k]["value"], "kind": "level", "distance": f.items[k]["value"] - p,
             "p": None, "n": None} for k, name in outlook_mod.LEVEL_NAMES if k in f.items],
        "edge": None if not hist else {"sessions": hist["sessions"], "from": hist["from"], "to": hist["to"],
                                        "race": hist["race"], "baseline": hist["baseline"],
                                        "patterns": hist["patterns"],
                                        "explain": {k: {"basics": v[0], "pro": v[1]} for k, v in pat.EXPLAIN.items()}},
        "overlays": _overlays(live, d5),
        "flags": flags,
        "upcoming_events": [{"title": e["title"], "when": e["when"].isoformat(), "impact": e["impact"],
                             "country": e["country"]} for e in up],
    }


# Two depths for every vote: what it means in plain English, and the exact rule behind it.
EXPLAIN = {
    "VWAP": ("VWAP is the average price everyone has paid today. Above it, buyers are winning the session; "
             "below it, sellers are.",
             "Vote +1 if price > VWAP + 0.15x 5-min ATR, -1 if below VWAP - 0.15x ATR, else 0. Institutions "
             "benchmark fills to VWAP, so it acts as the session's pivot."),
    "Day change": ("Is the market up or down since the last session closed?",
                   "Vote +1 above +0.05%, -1 below -0.05%. Measured against the prior CME session close "
                   "(5 p.m. ET), not the 4 p.m. stock-market close."),
    "Daily trend": ("The bigger picture: are the 20-day and 50-day averages stacked up (uptrend) or down "
                    "(downtrend)?",
                    "+1 only if price > 20-day SMA > 50-day SMA; -1 only if fully stacked down; mixed = 0. "
                    "Intraday trades with the daily trend have the wind at their back, but this turns slowly."),
}
CONTEXT_EXPLAIN = {
    "VIX": "The VIX is Wall Street's 'fear gauge'. When it jumps, investors are buying protection and stocks "
           "usually struggle.",
    "US 10Y yield": "Rising Treasury yields make future profits worth less today, which weighs on stocks "
                    "(especially tech) and on gold.",
    "US Dollar Index": "A stronger dollar makes gold, oil and foreign currencies cheaper in dollar terms, so "
                       "they tend to fall when it rises.",
    "S&P 500 futures": "If the broad market agrees with this move, more money is behind it.",
    "Nasdaq-100 futures": "Crypto and tech-heavy markets tend to move with the Nasdaq; agreement adds weight.",
}


def _now_facts(f: Facts, now: Dict) -> None:
    why = "; ".join(f"{c['name']} {c['vote']:+d} ({c['why']})" for c in now["components"])
    f.add("now_read", "Right-now read (last 1-3 hours)",
          f"{now['lean']} {now['score']:+d} of {now['max_score']}: {why}".replace("−", "-"), "text", "analyst rules")
    f.add("off_high_3h", "Points below the 3-hour high", now["off_high"])
    f.add("off_low_3h", "Points above the 3-hour low", now["off_low"])
    f.add("high_3h", f"3-hour high (set at {now['high_3h_time']} ET)", now["high_3h"])
    f.add("low_3h", f"3-hour low (set at {now['low_3h_time']} ET)", now["low_3h"])


DAY_TYPE_NAMES = {"trend_up": "Trending up", "trend_down": "Trending down", "rotational": "Rotational",
                  "developing": "Undecided", "early": "Too early to tell"}


def _outlook_facts(f: Facts, look: Dict, live: Dict, inst: Instrument) -> None:
    """Forward-looking numbers become citable facts, so Claude can only quote what history shows."""
    dt = look["day_type"]
    f.add("day_type", "Day type so far", f"{DAY_TYPE_NAMES[dt['type']]} ({dt['crosses']} VWAP crosses in the last "
          f"2 hours; price {dt['dist_atr']:+.1f} 5-min ATRs from VWAP)", "text", "analyst rules")
    h, b = dt.get("history"), dt.get("baseline")
    if h and h.get("rate") is not None and dt["type"] not in ("early", "developing"):
        f.add("day_type_hist", "How often this day-type read held into the close",
              f"{h['rate']:.0%} of {h['n']} past reads extended further by 15:55 ET (all reads: "
              f"{(b or {}).get('rate', 0):.0%})", "text", "history")
    r = look.get("range")
    if r:
        f.add("range_rest", "Typical move from now to 16:00 ET (past sessions, same time of day)",
              f"up {r['up_median']:,.{f.dp}f} / down {r['down_median']:,.{f.dp}f} points median; 80% of sessions "
              f"stayed within up {r['up_p80']:,.{f.dp}f} / down {r['down_p80']:,.{f.dp}f} (n={r['n']})", "text", "history")
    for n, o in enumerate(look["odds"], 1):
        f.add(f"odds{n}", f"Odds of reaching {o['name']} by 4 p.m.",
              f"{o['name']} at {o['level']:,.{f.dp}f} ({o['distance']:+,.{f.dp}f} pts): reached on {o['p']:.0%} "
              f"of {o['n']} past sessions from this time", "text", "history")
    for n, e in enumerate(look["recent"], 1):
        s = e["stats"]
        wr = f"{s['win_rate']:.0%}" if s.get("win_rate") is not None else "n/a"
        f.add(f"pat{n}", f"Pattern at {e['time']} ET",
              f"{e['label']} ({'up' if e['dir'] > 0 else 'down'}) at {e['time']} ET; on {inst.symbol} history it "
              f"won {wr} of {s.get('decided') or 0} races vs {(s.get('baseline') or 0):.0%} baseline "
              f"({outlook_mod.VERDICT_TEXT.get(s.get('verdict'), 'unmeasured')})", "text", "history")
    for n, g in enumerate(live["open_fvgs"][:4], 1):
        f.add(f"fvg{n}", "Open fair value gap",
              f"{'Bullish' if g['dir'] > 0 else 'Bearish'} FVG {g['lo']:,.{f.dp}f}-{g['hi']:,.{f.dp}f} "
              f"({g['side']} price, {g['filled']:.0%} filled, {'tested' if g['tested'] else 'untested'})",
              "text", "analyst rules")
    if dt.get("pullback"):
        f.add("pullback", "Move against the day type right now", dt["pullback"], "text", "analyst rules")
    lb = live.get("last_break")
    if lb:
        f.add("structure", "Last market-structure break",
              f"{'Change of character' if lb['kind'] == 'choch' else 'Break of structure'} "
              f"{'up' if lb['dir'] > 0 else 'down'} at {lb['time']:%H:%M} ET through {lb.get('level', 0):,.{f.dp}f}",
              "text", "analyst rules")


def _overlays(live: Dict, d5) -> Dict:
    """Shapes for the chart: open FVG boxes, liquidity lines and pattern markers (today only)."""
    sess_start = d5[d5["tday"] == d5["tday"].iat[-1]].index[0]
    ms = lambda t: int(max(t, sess_start).timestamp() * 1000)  # noqa: E731
    # Keep the chart readable: the two nearest gaps on each side, equal highs/lows only, last 4 markers.
    near = [g for g in live["open_fvgs"] if g["side"] != "below"][:2] + [g for g in live["open_fvgs"] if g["side"] == "below"][:2]
    marks = [e for e in live["recent"] if e["time"] >= sess_start
             and e["kind"] in ("sweep_key", "sweep_swing", "choch", "bos", "sweep_choch")][-4:]
    return {
        "fvgs": [{"lo": g["lo"], "hi": g["hi"], "dir": g["dir"], "t": ms(g["time"])} for g in near],
        "pools": [{"price": p["price"], "side": p["side"], "equal": p["equal"]} for p in live["pools"][:6] if p["equal"]],
        "markers": [{"t": int(e["time"].timestamp() * 1000), "kind": e["kind"], "dir": e["dir"],
                     "price": float(d5["High"].iat[e["i"]] if e["dir"] < 0 else d5["Low"].iat[e["i"]])}
                    for e in marks],
    }


def score(facts: Dict, ctx_votes: List[tuple], now: Optional[Dict] = None) -> Dict:
    """Two reads on different clocks, then combined:
    - session: who has won since the 6 p.m. ET Globex open (VWAP, change, daily trend, other markets);
    - now: what the last 1-3 hours are doing (momentum.read).
    When they point opposite ways the overall lean is 'mixed' (neutral), never the louder one."""
    v = lambda k: facts[k]["value"] if k in facts else None  # noqa: E731
    comps = []
    thresholds = {label: (effect, thr) for _, label, effect, thr, _ in ctx_votes}

    def vote(name, val, ids, why):
        if name in EXPLAIN:
            basics, pro = EXPLAIN[name]
        else:
            effect, thr = thresholds.get(name, (1, 0))
            basics = CONTEXT_EXPLAIN.get(name, f"How {name} moved today.")
            pro = (f"Counts as a move beyond ±{thr}% vs its prior close. It's a "
                   f"{'tailwind' if effect > 0 else 'headwind'} when {name} rises.")
        comps.append({"name": name, "vote": val, "facts": ids, "why": why, "basics": basics, "pro": pro,
                      "group": "session"})

    p, vw = v("price"), v("vwap")
    # Dead zone: differences smaller than a fraction of a 5-min ATR are noise, not signal.
    dz = (v("atr5m") or 0) * 0.15
    if vw is not None:
        val = 1 if p > vw + dz else -1 if p < vw - dz else 0
        vote("VWAP", val, ["price", "vwap"], {1: "above VWAP", -1: "below VWAP", 0: "sitting on VWAP"}[val])
    ch = v("change")
    if ch is not None:
        val = 1 if ch > 0.05 else -1 if ch < -0.05 else 0
        vote("Day change", val, ["change"], f"{ch:+.2f}% on the session")
    s20, s50 = v("sma20"), v("sma50")
    if s20 and s50:
        if p > s20 > s50:
            vote("Daily trend", 1, ["price", "sma20", "sma50"], "price > 20-day > 50-day SMA (uptrend)")
        elif p < s20 < s50:
            vote("Daily trend", -1, ["price", "sma20", "sma50"], "price < 20-day < 50-day SMA (downtrend)")
        else:
            vote("Daily trend", 0, ["price", "sma20", "sma50"], "daily averages mixed")
    for fid, label, effect, thr, chg in ctx_votes:
        if chg > thr:
            vote(label, effect, [fid], f"{label} up {chg:+.2f}% ({'tailwind' if effect > 0 else 'headwind'})")
        elif chg < -thr:
            vote(label, -effect, [fid], f"{label} down {chg:+.2f}% ({'headwind' if effect > 0 else 'tailwind'})")
        else:
            vote(label, 0, [fid], f"{label} flat ({chg:+.2f}%)")

    lean_of = lambda t: "bullish" if t >= 2 else "bearish" if t <= -2 else "neutral"  # noqa: E731
    s_total = sum(c["vote"] for c in comps)
    session = {"lean": lean_of(s_total), "score": s_total, "max_score": len(comps)}
    now_part = {"lean": "neutral", "score": 0, "max_score": 0}
    if now:
        for c in now["components"]:
            comps.append({**c, "facts": ["now_read"], "group": "now"})
        now_part = {k: now[k] for k in ("lean", "score", "max_score")}
    total = sum(c["vote"] for c in comps)
    max_score = len(comps)
    mixed = "neutral" not in (session["lean"], now_part["lean"]) and session["lean"] != now_part["lean"]
    lean = "neutral" if mixed else lean_of(total)
    ratio = abs(total) / max_score if max_score else 0
    confidence = "low" if mixed else "high" if ratio >= 0.6 else "medium" if ratio >= 0.35 else "low"
    note = None
    if mixed:
        note = (f"Mixed: the session is {session['lean']} but the last hour or two is {now_part['lean']}. "
                f"On past data neither side has reliably won these standoffs, so treat it as a coin flip.")
    method = (f"Two reads on different clocks. Session ({session['max_score']} checks): who has won since the "
              f"6 p.m. ET open. Right now ({now_part['max_score']} checks): what the last 1-3 hours are doing. "
              f"Each check votes +1, -1 or 0; +2 or more = bullish, -2 or less = bearish. If the two reads point "
              f"opposite ways the lean is mixed. Agreement = |total| / {max_score}: 60%+ high, 35%+ medium. "
              f"It measures how many checks agree, not how likely the lean is to be right. A high-impact "
              f"event within 30 minutes caps it at low.")
    return {"lean": lean, "score": total, "max_score": max_score, "confidence": confidence, "components": comps,
            "method": method, "session": session, "now": {**now_part, **({k: now[k] for k in (
                "off_high", "off_low", "high_3h", "high_3h_time", "low_3h", "low_3h_time")} if now else {})},
            "mixed": mixed, "mixed_note": note}


def _flags(facts: Dict, i: Dict, upcoming: List[Dict], now: datetime) -> List[Dict]:
    out = []
    for e in upcoming:
        mins = (e["when"] - now).total_seconds() / 60
        if e["impact"] == "High" and mins <= 30:
            out.append({"type": "event", "severity": "high",
                        "text": f"{e['title']} ({e['country']}) in {int(mins)} min - expect a volatility spike"})
        elif e["impact"] == "High" and mins <= 120:
            out.append({"type": "event", "severity": "medium",
                        "text": f"{e['title']} ({e['country']}) in {int(mins)} min"})
    rsi = i["rsi14"]
    if rsi >= 75:
        out.append({"type": "momentum", "severity": "medium", "text": f"RSI {rsi:.0f}: stretched to the upside"})
    elif rsi <= 25:
        out.append({"type": "momentum", "severity": "medium", "text": f"RSI {rsi:.0f}: stretched to the downside"})
    rv = i["rel_volume_30m"]
    if rv and rv >= 2.5:
        out.append({"type": "volume", "severity": "medium", "text": f"Volume {rv:.1f}x normal for this time of day"})
    age = (now - i["last_bar_time"]).total_seconds() / 60
    if age > 30:
        out.append({"type": "data", "severity": "medium",
                    "text": f"Latest bar is {int(age)} min old - market closed or feed delayed"})
    return out
