"""Indicator library ("trackers"): what each one is, why you'd use it, and what it says right now.

Readings are plain code from the fact sheet - no AI. Each tracker explains itself at two depths:
`basics` for someone new, `pro` for how experienced traders actually use it (and where it fails).
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .instruments import Instrument

Facts = Dict[str, Dict]


def _v(f: Facts, k: str) -> Optional[float]:
    x = f.get(k, {}).get("value")
    return x if isinstance(x, (int, float)) else None


def _d(f: Facts, k: str) -> str:
    return f.get(k, {}).get("display", "n/a")


def _pct(a: float, b: float) -> float:
    return (a / b - 1) * 100


def _side(price: float, level: float, dead: float = 0.0) -> int:
    return 1 if price > level + dead else -1 if price < level - dead else 0


def _ma50(f: Facts, inst: Instrument):
    p, m = _v(f, "price"), _v(f, "sma50")
    if m is None:
        return None
    gap = _pct(p, m)
    s = _side(p, m, m * 0.001)
    text = {1: f"Price is {abs(gap):.1f}% above its 50-day average: the multi-week trend is up.",
            -1: f"Price is {abs(gap):.1f}% below its 50-day average: the multi-week trend is down.",
            0: "Price is sitting right on its 50-day average: the bigger trend is undecided."}[s]
    return {"value": _d(f, "sma50"), "reading": text, "tone": {1: "bull", -1: "bear", 0: "neutral"}[s],
            "facts": ["price", "sma50"]}


def _ma200(f: Facts, inst: Instrument):
    p, m = _v(f, "price"), _v(f, "sma200")
    if m is None:
        return None
    s = _side(p, m, m * 0.001)
    text = {1: f"{abs(_pct(p, m)):.1f}% above the 200-day: long-term bull market territory.",
            -1: f"{abs(_pct(p, m)):.1f}% below the 200-day: long-term trend is down; rallies often get sold.",
            0: "Testing the 200-day: a major long-term decision point."}[s]
    return {"value": _d(f, "sma200"), "reading": text, "tone": {1: "bull", -1: "bear", 0: "neutral"}[s],
            "facts": ["price", "sma200"]}


def _ema20(f: Facts, inst: Instrument):
    p, e, atr = _v(f, "price"), _v(f, "ema20"), _v(f, "atr5m") or 0
    if e is None:
        return None
    s = _side(p, e, atr * 0.15)
    dist = p - e
    text = {1: f"Price is above the 5-min EMA20 by {abs(dist):,.2f} pts: short-term buyers in control. "
               f"Pullbacks toward {_d(f, 'ema20')} are where trend traders look to rejoin.",
            -1: f"Price is below the 5-min EMA20 by {abs(dist):,.2f} pts: short-term sellers in control. "
                f"Bounces into {_d(f, 'ema20')} are where trend traders look to sell.",
            0: "Price is hugging the EMA20: no short-term trend right now (chop)."}[s]
    return {"value": _d(f, "ema20"), "reading": text, "tone": {1: "bull", -1: "bear", 0: "neutral"}[s],
            "facts": ["price", "ema20"]}


def _atr(f: Facts, inst: Instrument):
    a5, ad = _v(f, "atr5m"), _v(f, "atr_daily")
    if a5 is None:
        return None
    risk = a5 * inst.point_value
    text = (f"A typical 5-min bar moves {_d(f, 'atr5m')} pts; a typical day moves {_d(f, 'atr_daily')} pts. "
            f"A stop 1 ATR away on {inst.symbol} risks about ${risk:,.0f} per contract.")
    return {"value": f"{_d(f, 'atr5m')} / {_d(f, 'atr_daily')}", "value_label": "5-min / daily",
            "reading": text, "tone": "info", "facts": ["atr5m", "atr_daily"]}


def _vwap(f: Facts, inst: Instrument):
    p, w, atr = _v(f, "price"), _v(f, "vwap"), _v(f, "atr5m") or 0
    if w is None:
        return None
    s = _side(p, w, atr * 0.15)
    text = {1: "Above VWAP: the average buyer today is in profit, so dips tend to get bought.",
            -1: "Below VWAP: the average buyer today is losing, so rallies tend to get sold.",
            0: "Right at VWAP: the session's fair value - expect a fight here."}[s]
    return {"value": _d(f, "vwap"), "reading": text, "tone": {1: "bull", -1: "bear", 0: "neutral"}[s],
            "facts": ["price", "vwap"]}


def _rsi(f: Facts, inst: Instrument):
    r = _v(f, "rsi")
    if r is None:
        return None
    if r >= 70:
        text, tone = f"RSI {r:.0f}: overbought - momentum is strong but stretched; chasing here is risky.", "neutral"
    elif r <= 30:
        text, tone = f"RSI {r:.0f}: oversold - selling is stretched; watch for a snap-back.", "neutral"
    elif r >= 55:
        text, tone = f"RSI {r:.0f}: momentum leaning up.", "bull"
    elif r <= 45:
        text, tone = f"RSI {r:.0f}: momentum leaning down.", "bear"
    else:
        text, tone = f"RSI {r:.0f}: balanced - no momentum edge.", "neutral"
    return {"value": _d(f, "rsi"), "reading": text, "tone": tone, "facts": ["rsi"]}


def _ema_cross(f: Facts, inst: Instrument):
    e9, e21, atr = _v(f, "ema9"), _v(f, "ema21"), _v(f, "atr5m") or 0
    if e9 is None or e21 is None:
        return None
    s = _side(e9, e21, atr * 0.15)
    text = {1: "Fast EMA (9) above slow (21): short-term momentum up.",
            -1: "Fast EMA (9) below slow (21): short-term momentum down.",
            0: "EMAs tangled together: sideways, crosses here are unreliable."}[s]
    return {"value": f"{_d(f, 'ema9')} / {_d(f, 'ema21')}", "value_label": "EMA9 / EMA21", "reading": text,
            "tone": {1: "bull", -1: "bear", 0: "neutral"}[s], "facts": ["ema9", "ema21"]}


def _macd(f: Facts, inst: Instrument):
    m, s, h = _v(f, "macd"), _v(f, "macd_signal"), _v(f, "macd_hist")
    if m is None:
        return None
    up = h > 0
    text = (f"MACD {'above' if up else 'below'} its signal line (histogram {h:+.2f}): momentum is "
            f"{'building up' if up else 'building down'}"
            + (" while MACD is below zero - an early turn, not yet a trend." if up and m < 0 else
               " while MACD is above zero - an early turn lower." if not up and m > 0 else "."))
    return {"value": _d(f, "macd_hist"), "value_label": "histogram", "reading": text,
            "tone": "bull" if up else "bear", "facts": ["macd", "macd_signal", "macd_hist"]}


def _bollinger(f: Facts, inst: Instrument):
    b = _v(f, "bb_pctb")
    if b is None:
        return None
    if b > 1:
        text, tone = "Closed above the upper band: an unusually strong push - either a breakout or a stretch.", "neutral"
    elif b < 0:
        text, tone = "Closed below the lower band: an unusually strong drop - either a breakdown or a stretch.", "neutral"
    elif b >= 0.8:
        text, tone = "Riding near the upper band: buyers pressing.", "bull"
    elif b <= 0.2:
        text, tone = "Riding near the lower band: sellers pressing.", "bear"
    else:
        text, tone = "Inside the middle of the bands: no stretch either way.", "neutral"
    return {"value": f"{_d(f, 'bb_lower')} – {_d(f, 'bb_upper')}", "value_label": "lower – upper",
            "reading": text, "tone": tone, "facts": ["bb_pctb", "bb_upper", "bb_lower"]}


def _rvol(f: Facts, inst: Instrument):
    r = _v(f, "rvol")
    if r is None:
        return None
    if r >= 1.5:
        text = f"{r:.1f}x normal volume for this time of day: big players are active - moves are more believable."
    elif r <= 0.7:
        text = f"{r:.1f}x normal volume: quiet tape - breakouts are more likely to fail."
    else:
        text = f"{r:.1f}x normal volume: ordinary participation."
    return {"value": f"{r:.2f}x", "reading": text, "tone": "info", "facts": ["rvol"]}


def _prior_day(f: Facts, inst: Instrument):
    p, hi, lo = _v(f, "price"), _v(f, "prior_high"), _v(f, "prior_low")
    if hi is None or lo is None:
        return None
    if p > hi:
        text, tone = "Trading above yesterday's high: buyers broke out of the prior range.", "bull"
    elif p < lo:
        text, tone = "Trading below yesterday's low: sellers broke out of the prior range.", "bear"
    else:
        text, tone = "Inside yesterday's range: the edges are the levels to watch.", "neutral"
    return {"value": f"{_d(f, 'prior_low')} – {_d(f, 'prior_high')}", "value_label": "low – high",
            "reading": text, "tone": tone, "facts": ["price", "prior_high", "prior_low"]}


def _opening_range(f: Facts, inst: Instrument):
    p, hi, lo = _v(f, "price"), _v(f, "or_high"), _v(f, "or_low")
    if hi is None or lo is None:
        return None
    if p > hi:
        text, tone = "Above the first 30 minutes' high: the opening breakout went up.", "bull"
    elif p < lo:
        text, tone = "Below the first 30 minutes' low: the opening breakout went down.", "bear"
    else:
        text, tone = "Still inside the opening range: the day hasn't picked a direction.", "neutral"
    return {"value": f"{_d(f, 'or_low')} – {_d(f, 'or_high')}", "value_label": "low – high",
            "reading": text, "tone": tone, "facts": ["price", "or_high", "or_low"]}


def _context(f: Facts, inst: Instrument):
    rows = [(k, v) for k, v in f.items() if k.startswith("ctx") and not k.endswith("_level")]
    if not rows:
        return None
    parts = [f"{v['label'].replace(' change vs prior close', '')} {v['display']}" for _, v in rows]
    return {"value": f"{len(rows)} markets", "reading": "; ".join(parts) + ".", "tone": "info",
            "facts": [k for k, _ in rows]}


# id -> catalog entry. Order is the order shown in the chooser.
CATALOG: List[Dict] = [
    {"id": "ma50", "name": "MA50 · 50-day average", "category": "Trend", "default": True, "fn": _ma50,
     "what": "The average closing price of the last 50 trading days (about 2½ months).",
     "basics": "It smooths out daily noise so you can see the big-picture direction. Price above a rising MA50 "
               "means the market has been going up for weeks; below a falling one means it's been going down. "
               "Trading in the same direction as the MA50 puts the bigger trend on your side.",
     "pro": "Fund managers watch the 50-day, so it often acts as support in uptrends and resistance in "
            "downtrends - first touches matter most. It lags by design: a V-shaped reversal won't show for "
            "weeks. Use it to choose your side of the market, not to time entries."},
    {"id": "ema20", "name": "EMA20 · 20-bar exponential average (5-min)", "category": "Trend", "default": True,
     "fn": _ema20,
     "what": "An average of the last 20 five-minute bars (~100 minutes) that weights recent prices more.",
     "basics": "Because it reacts quickly, it shows the short-term trend you're actually trading in. When price "
               "stays above it, buyers are in control; below it, sellers are. In a strong trend, price often "
               "pulls back to the EMA20 and bounces - a common place to join the move.",
     "pro": "The first pullback to the 20 EMA after a breakout is a classic continuation entry; the 3rd-4th "
            "touch fails more often. In ranges price slices through it repeatedly - if it's flat, ignore it. "
            "Pair with VWAP: trend days hold both; rotation days chop around both."},
    {"id": "atr14", "name": "ATR14 · Average True Range", "category": "Volatility", "default": True, "fn": _atr,
     "what": "How far price typically moves in one bar, averaged over the last 14 bars. Direction doesn't count.",
     "basics": "ATR tells you how wild the market is right now, so you can size your risk. If the 5-minute ATR "
               "is 35 points, a 10-point stop will get hit by normal noise. It's the most useful number for "
               "sizing: wider ATR = fewer contracts.",
     "pro": "Stops of 1-1.5x ATR sit outside noise; targets of 2-3x ATR keep reward:risk sane. Contracts = "
            "risk budget / (stop in pts x $ per pt). Compare today's daily ATR to the 20-day norm: expansion "
            "means trend potential, compression often precedes a breakout."},
    {"id": "vwap", "name": "VWAP · Volume-weighted average price", "category": "Levels", "default": True,
     "fn": _vwap,
     "what": "The average price everyone has paid today, weighted by how much traded at each price.",
     "basics": "Think of it as today's 'fair price'. Above VWAP, the average buyer is winning and tends to defend "
               "their position; below it, the average buyer is losing and tends to sell bounces.",
     "pro": "Institutions benchmark execution to VWAP, which is why it acts as a magnet and a pivot. Strong "
            "trend days rarely revisit it after 10:30 ET; a reclaim or loss of VWAP after the open is a "
            "high-quality trigger. It resets each session at 6 p.m. ET here (CME session)."},
    {"id": "rsi", "name": "RSI14 · Relative Strength Index", "category": "Momentum", "default": True, "fn": _rsi,
     "what": "A 0-100 gauge of how strong recent up moves were compared to down moves (14 bars).",
     "basics": "Above 70 the market has run up fast ('overbought'); below 30 it has dropped fast ('oversold'). "
               "That doesn't mean it must reverse - it means chasing is riskier.",
     "pro": "In strong trends RSI can pin at 70+ for hours; 40-50 holding in an uptrend (50-60 in a downtrend) "
            "is often the better tell. Divergence (new price high, lower RSI high) warns of exhaustion but "
            "needs price confirmation."},
    {"id": "ma200", "name": "MA200 · 200-day average", "category": "Trend", "default": False, "fn": _ma200,
     "what": "The average close of the last 200 trading days (about 10 months).",
     "basics": "The line most of Wall Street uses to decide 'bull market or bear market'. Above it, the long-term "
               "trend is up.",
     "pro": "Headline-level support/resistance; the 50 crossing the 200 ('golden/death cross') is widely "
            "reported but slow. For a day trader it frames the regime, not the trade."},
    {"id": "ema_cross", "name": "EMA 9 / 21 cross (5-min)", "category": "Trend", "default": False,
     "fn": _ema_cross,
     "what": "A fast (9) and slow (21) average of 5-minute prices. Their crossing marks momentum shifts.",
     "basics": "When the fast line is above the slow line, short-term momentum is up. This is one of the votes "
               "in the rules lean.",
     "pro": "Crosses whipsaw in ranges; filter with ATR (this app ignores gaps under 0.15x 5-min ATR) or "
            "only take crosses in the direction of VWAP and the daily trend."},
    {"id": "macd", "name": "MACD (12, 26, 9) · 5-min", "category": "Momentum", "default": False, "fn": _macd,
     "what": "The gap between a 12-bar and 26-bar EMA, compared with its own 9-bar average.",
     "basics": "When the MACD line is above its signal line (positive histogram), momentum is building upward; "
               "below means building downward.",
     "pro": "Histogram shrinking toward zero = momentum fading before price turns. It's two moving averages "
            "stacked, so it lags; best as confirmation, not a trigger."},
    {"id": "bollinger", "name": "Bollinger Bands (20, 2) · 5-min", "category": "Volatility", "default": False,
     "fn": _bollinger,
     "what": "A 20-bar average with bands 2 standard deviations above and below it.",
     "basics": "Price outside the bands is unusually stretched. Bands squeezing together mean the market is "
               "coiling - a bigger move often follows.",
     "pro": "In trends price 'walks the band' - touches are not sell signals. A squeeze plus a volume surge is "
            "the classic breakout setup; mean-reversion off the bands works best on low-volume range days."},
    {"id": "rvol", "name": "Relative volume", "category": "Volume", "default": False, "fn": _rvol,
     "what": "Volume in the last 30 minutes compared with the same 30 minutes on recent days.",
     "basics": "Moves on high volume are more believable because more money is behind them. Low volume moves "
               "fade more easily.",
     "pro": "RVOL above 1.5-2x around a key level separates real breakouts from stop runs. Expect spikes at "
            "8:30 ET data, the 9:30 open and 2 p.m. Fed releases."},
    {"id": "prior_day", "name": "Prior day high / low", "category": "Levels", "default": False,
     "fn": _prior_day,
     "what": "Yesterday's session high and low.",
     "basics": "Lots of traders place orders around yesterday's extremes, so price often reacts there.",
     "pro": "Breaks above/below with volume often extend about one ATR; failed breaks reverse back into the "
            "range fast. Both are in the chart as dashed lines."},
    {"id": "opening_range", "name": "Opening range (9:30-10:00 ET)", "category": "Levels", "default": False,
     "fn": _opening_range,
     "what": "The high and low of the first 30 minutes of the stock market session (index futures).",
     "basics": "The first half hour sets the day's early battle lines. A clean break of either side often sets "
               "the day's direction.",
     "pro": "ORB strategies trade the first break with a stop at the other side or the midpoint; wide opening "
            "ranges (over 1 daily ATR) tend to mean-revert instead."},
    {"id": "context", "name": "Cross-market context", "category": "Market context", "default": False,
     "fn": _context,
     "what": "How related markets (VIX, the dollar, yields, sister indexes) moved today.",
     "basics": "Markets move together. A spike in the VIX 'fear index' or a jump in yields usually pressures "
               "stocks; a strong dollar weighs on gold, oil and foreign currencies.",
     "pro": "When your instrument disagrees with its usual drivers, either it's showing relative strength or "
            "it's about to catch up - check which side the volume is on. These feed the rules lean."},
]

BY_ID = {t["id"]: t for t in CATALOG}


def readings(facts: Facts, inst: Instrument) -> List[Dict]:
    """Every tracker's current reading (the UI shows only the ones you've picked)."""
    out = []
    for t in CATALOG:
        try:
            r = t["fn"](facts, inst)
        except Exception:
            r = None
        if r:
            out.append({k: v for k, v in t.items() if k != "fn"} | r)
    return out
