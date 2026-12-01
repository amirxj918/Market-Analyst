"""Price-action patterns as code: fair value gaps, liquidity sweeps, market structure and candles.

Everything here is deterministic arithmetic on 5-minute bars, so the same rules can be replayed
over months of history (see edge.py) to measure whether each pattern has actually led anywhere.

Definitions (bullish shown; bearish is the mirror):
- Fair value gap (FVG): bar 3's low is above bar 1's high, leaving a price gap the middle bar
  skipped through. Only gaps at least 0.3x the 5-min ATR count. A *retest* is the first later bar
  that trades back into the gap without closing through it. A close through the far side
  invalidates it.
- Liquidity sweep: a bar trades below a level where stops likely sit (prior-day low, overnight
  low, or an unbroken swing low) and closes back above it in the same bar. Expected move: up.
- Break of structure (BOS): a close above the last confirmed swing high while the trend is
  already up. Change of character (CHoCH): the same break when the trend was down - an early
  sign it's turning. Swings are confirmed 3 bars after they print.
- Engulfing: a bullish candle whose body covers the previous bearish body, at least 0.5 ATR.
- Pin bar (hammer): a long lower wick (2x the body, 60% of the range) after a dip.
- Displacement: one candle with a body of 1.5 ATR or more closing near its high.
"""
from __future__ import annotations

from datetime import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import indicators

SWING_K = 3            # bars on each side that make a swing point
FVG_MIN_ATR = 0.3
RTH_OPEN = time(9, 30)

LABELS = {
    "fvg_formed": "Fair value gap formed",
    "fvg_retest": "Fair value gap retest",
    "sweep_key": "Liquidity sweep of a key level",
    "sweep_swing": "Liquidity sweep of a swing point",
    "bos": "Break of structure",
    "choch": "Change of character",
    "engulfing": "Engulfing candle",
    "pin_bar": "Pin bar",
    "displacement": "Displacement candle",
    "sweep_choch": "Sweep, then change of character",
}

EXPLAIN = {
    "fvg_formed": (
        "A fast candle moved so hard it left a gap between the candles on either side of it. "
        "Traders read that as one side overpowering the other, and the gap as a zone price may come "
        "back to 'fill'.",
        "Measured here as a continuation signal from the moment the gap completes. ICT-style traders "
        "care more about the retest; a gap that forms with high volume and breaks structure is the "
        "classic 'displacement + FVG' entry model."),
    "fvg_retest": (
        "Price came back into an earlier gap for the first time. Many traders expect the gap to act "
        "like support (bullish gap) or resistance (bearish gap) and push price away again.",
        "First touch only; a close through the far side voids it. Measured from the close of the "
        "touching bar. Gaps on higher timeframes and in the direction of the session trend are "
        "usually rated higher - check the split stats before trusting it."),
    "sweep_key": (
        "Price poked past a level where lots of stop orders sit (yesterday's or overnight high/low), "
        "then snapped back. That often means big players used those stops to fill their orders "
        "before pushing the other way.",
        "One-bar sweep: wick beyond the level, close back inside, first time that level is taken "
        "this session. Expected move is a reversal away from the swept level."),
    "sweep_swing": (
        "Same idea as a key-level sweep, but at a recent swing high or low - smaller pools of stops.",
        "Swing = highest/lowest bar with 3 bars either side, still untouched. Smaller pools mean "
        "weaker signals on average; equal highs/lows (two swings at the same price) are the "
        "juiciest targets."),
    "bos": (
        "Price closed beyond the last swing point in the direction it was already trending - the "
        "trend is still alive.",
        "Continuation signal. BOS late in an extended move often marks exhaustion rather than "
        "strength; the stats here pool all of them."),
    "choch": (
        "Price broke the last swing point against the trend - the first crack that the trend may "
        "be changing.",
        "Early reversal signal and frequently a trap in strong trends. ICT models look for a CHoCH "
        "right after a liquidity sweep; that combination is worth tracking separately as your "
        "journal grows."),
    "engulfing": (
        "One candle completely swallowed the previous one in the opposite direction - a quick "
        "shift in control.",
        "Body at least 0.5x ATR so tiny candles don't count. Best near a level; mid-range "
        "engulfings are mostly noise."),
    "pin_bar": (
        "A candle with a long tail: price was pushed hard one way and rejected. A long lower tail "
        "after a dip is a 'hammer' (buyers stepped in).",
        "Wick at least 2x the body and 60% of the range, range at least 0.8 ATR, after a 3-bar "
        "move into it."),
    "displacement": (
        "One big, decisive candle - someone with size pushed price fast.",
        "Body at least 1.5x ATR closing in the outer quarter of its range. Displacement is what "
        "creates most fair value gaps."),
    "sweep_choch": (
        "The textbook smart-money reversal: price grabs liquidity past a level, then breaks the last "
        "swing the other way. Stops got taken, and the market immediately shows it wants to reverse.",
        "Counted when a change of character prints within 6 bars (30 min) after a sweep in the same "
        "direction. Rarer than either piece alone, so its sample is small - watch the interval."),
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Adds trading day, ATR, session VWAP, EMAs and prior-session levels to 5-min bars (ET index)."""
    d = indicators.base(df)
    daily = d.groupby("tday").agg(dh=("High", "max"), dl=("Low", "min"), dc=("Close", "last"))
    prior = daily.shift()
    d["prior_high"] = d["tday"].map(prior["dh"])
    d["prior_low"] = d["tday"].map(prior["dl"])
    d["prior_close"] = d["tday"].map(prior["dc"])
    # Overnight range (before the 9:30 stock-market open), known from 9:30 until the 5 p.m. break.
    tod = d.index.time
    overnight = np.array([t < RTH_OPEN or t >= time(18, 0) for t in tod])
    on = d[overnight].groupby("tday").agg(onh=("High", "max"), onl=("Low", "min"))
    known = np.array([RTH_OPEN <= t < time(17, 0) for t in tod])
    d["on_high"] = np.where(known, d["tday"].map(on["onh"]), np.nan)
    d["on_low"] = np.where(known, d["tday"].map(on["onl"]), np.nan)
    # Daily ATR from completed sessions only (no peeking at today's range).
    rng = (daily["dh"] - daily["dl"]).rolling(14, min_periods=5).mean().shift()
    d["datr"] = d["tday"].map(rng)
    return d


def detect(d: pd.DataFrame, equity: bool = True, tick: float = 0.25) -> Dict:
    """Finds every pattern in the prepared bars. Returns events (with direction), FVGs and swings."""
    O, H, L, C = (d[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
    atr = d["atr"].to_numpy(float)
    tday = d["tday"].to_numpy()
    n = len(d)
    events: List[Dict] = []

    def ev(i, kind, direction, **extra):
        events.append({"i": int(i), "kind": kind, "dir": int(direction), **extra})

    # ---- candles (vectorized) ----
    body = C - O
    rng = H - L
    upper = H - np.maximum(O, C)
    lower = np.minimum(O, C) - L
    pb = np.roll(body, 1)
    po, pc = np.roll(O, 1), np.roll(C, 1)
    eng_bull = (body > 0) & (pb < 0) & (O <= pc) & (C >= po) & (body >= 0.5 * atr)
    eng_bear = (body < 0) & (pb > 0) & (O >= pc) & (C <= po) & (-body >= 0.5 * atr)
    c3 = np.roll(C, 3)
    hammer = (lower >= 2 * np.abs(body)) & (lower >= 0.6 * rng) & (rng >= 0.8 * atr) & (np.roll(C, 1) < c3)
    star = (upper >= 2 * np.abs(body)) & (upper >= 0.6 * rng) & (rng >= 0.8 * atr) & (np.roll(C, 1) > c3)
    pos = np.where(rng > 0, (C - L) / np.where(rng > 0, rng, 1), 0.5)
    disp_bull = (body >= 1.5 * atr) & (pos >= 0.75)
    disp_bear = (-body >= 1.5 * atr) & (pos <= 0.25)
    for i in range(4, n):
        if tday[i] != tday[i - 1]:
            continue
        if eng_bull[i]: ev(i, "engulfing", 1)
        if eng_bear[i]: ev(i, "engulfing", -1)
        if hammer[i]: ev(i, "pin_bar", 1)
        if star[i]: ev(i, "pin_bar", -1)
        if disp_bull[i]: ev(i, "displacement", 1)
        if disp_bear[i]: ev(i, "displacement", -1)

    # ---- fair value gaps ----
    fvgs: List[Dict] = []
    for i in range(2, n):
        if not (tday[i] == tday[i - 1] == tday[i - 2]):
            continue
        if L[i] > H[i - 2] and L[i] - H[i - 2] >= FVG_MIN_ATR * atr[i]:
            fvgs.append({"i": i, "dir": 1, "lo": H[i - 2], "hi": L[i]})
        elif H[i] < L[i - 2] and L[i - 2] - H[i] >= FVG_MIN_ATR * atr[i]:
            fvgs.append({"i": i, "dir": -1, "lo": H[i], "hi": L[i - 2]})
    for g in fvgs:
        i, lo, hi, dr = g["i"], g["lo"], g["hi"], g["dir"]
        ev(i, "fvg_formed", dr, zone=(lo, hi))
        end = min(n, i + 1 + 2 * 288)  # follow it for up to ~2 sessions
        seg_l, seg_h, seg_c = L[i + 1:end], H[i + 1:end], C[i + 1:end]
        if dr > 0:
            touch = seg_l <= hi
            void = seg_c < lo
            deepest = np.minimum.accumulate(seg_l) if len(seg_l) else seg_l
        else:
            touch = seg_h >= lo
            void = seg_c > hi
            deepest = np.maximum.accumulate(seg_h) if len(seg_h) else seg_h
        t_idx = int(np.argmax(touch)) if touch.any() else None
        v_idx = int(np.argmax(void)) if void.any() else None
        g["touched"] = t_idx is not None
        g["void_at"] = None if v_idx is None else i + 1 + v_idx
        if t_idx is not None and (v_idx is None or t_idx < v_idx):
            j = i + 1 + t_idx
            if not ((dr > 0 and C[j] < lo) or (dr < 0 and C[j] > hi)):
                ev(j, "fvg_retest", dr, zone=(lo, hi))
        g["deepest"] = deepest  # used by live() for fill %

    # ---- swings, sweeps and structure (sequential) ----
    swings_hi: List[Dict] = []   # confirmed, not yet taken
    swings_lo: List[Dict] = []
    all_swings: List[Dict] = []
    trend = 0
    last_sh: Optional[Dict] = None
    last_sl: Optional[Dict] = None
    taken_key = set()
    ph, pl = d["prior_high"].to_numpy(float), d["prior_low"].to_numpy(float)
    onh, onl = d["on_high"].to_numpy(float), d["on_low"].to_numpy(float)
    k = SWING_K
    for j in range(n):
        if j and tday[j] != tday[j - 1]:
            taken_key = set()
            # Swings older than the previous session stop mattering.
            swings_hi = [s for s in swings_hi if j - s["i"] < 2 * 288]
            swings_lo = [s for s in swings_lo if j - s["i"] < 2 * 288]
        # confirm the swing that printed k bars ago
        c = j - k
        if c - k >= 0 and tday[c] == tday[j] and tday[c - k] == tday[c]:
            win_h, win_l = H[c - k:j + 1], L[c - k:j + 1]
            if H[c] == win_h.max() and (H[c] > H[c + 1:j + 1]).all():
                s = {"i": c, "price": float(H[c]), "type": "high"}
                swings_hi.append(s); all_swings.append(s); last_sh = s
            if L[c] == win_l.min() and (L[c] < L[c + 1:j + 1]).all():
                s = {"i": c, "price": float(L[c]), "type": "low"}
                swings_lo.append(s); all_swings.append(s); last_sl = s

        # key-level sweeps (first take of the level this session)
        keys = {}
        if not np.isnan(ph[j]):
            keys["prior_high"], keys["prior_low"] = ph[j], pl[j]
        if equity and not np.isnan(onh[j]):
            keys["overnight_high"], keys["overnight_low"] = onh[j], onl[j]
        for name, lvl in keys.items():
            if name in taken_key:
                continue
            if name.endswith("high") and H[j] > lvl + tick / 2:
                taken_key.add(name)
                if C[j] < lvl:
                    ev(j, "sweep_key", -1, level=float(lvl), level_name=name)
            elif name.endswith("low") and L[j] < lvl - tick / 2:
                taken_key.add(name)
                if C[j] > lvl:
                    ev(j, "sweep_key", 1, level=float(lvl), level_name=name)

        # swing sweeps / takes
        for s in list(swings_hi):
            if s["i"] < j and H[j] > s["price"] + tick / 2:
                swings_hi.remove(s)
                if C[j] < s["price"]:
                    ev(j, "sweep_swing", -1, level=s["price"])
        for s in list(swings_lo):
            if s["i"] < j and L[j] < s["price"] - tick / 2:
                swings_lo.remove(s)
                if C[j] > s["price"]:
                    ev(j, "sweep_swing", 1, level=s["price"])

        # structure breaks on closes
        if last_sh and not last_sh.get("broken") and C[j] > last_sh["price"] and last_sh["i"] < j:
            last_sh["broken"] = True
            ev(j, "choch" if trend < 0 else "bos", 1, level=last_sh["price"])
            trend = 1
        if last_sl and not last_sl.get("broken") and C[j] < last_sl["price"] and last_sl["i"] < j:
            last_sl["broken"] = True
            ev(j, "choch" if trend > 0 else "bos", -1, level=last_sl["price"])
            trend = -1

    # ---- confluence: the ICT reversal model, and which side of VWAP each signal fired on ----
    vwap = d["vwap"].to_numpy(float)
    sweeps = [e for e in events if e["kind"] in ("sweep_key", "sweep_swing")]
    for e in [x for x in events if x["kind"] == "choch"]:
        if any(s["dir"] == e["dir"] and e["i"] - 6 <= s["i"] < e["i"] for s in sweeps):
            ev(e["i"], "sweep_choch", e["dir"], level=e.get("level"))
    for e in events:
        side = C[e["i"]] - vwap[e["i"]]
        e["with_vwap"] = bool(side * e["dir"] > 0)

    events.sort(key=lambda e: e["i"])
    return {"events": events, "fvgs": fvgs, "swings": all_swings, "open_swings_hi": swings_hi,
            "open_swings_lo": swings_lo, "trend": trend}


def live(d: pd.DataFrame, found: Dict, lookback_bars: int = 24) -> Dict:
    """What matters right now: recent pattern events, open FVGs, untouched liquidity, structure."""
    n = len(d)
    price = float(d["Close"].iat[-1])
    atr = float(d["atr"].iat[-1])
    today = d["tday"].iat[-1]
    days = sorted(set(d["tday"]))
    keep_days = set(days[-2:])
    recent = [dict(e, time=d.index[e["i"]]) for e in found["events"]
              if e["i"] >= n - lookback_bars]

    open_fvgs = []
    for g in found["fvgs"]:
        if d["tday"].iat[g["i"]] not in keep_days or g["void_at"] is not None:
            continue
        lo, hi = g["lo"], g["hi"]
        seen = g["deepest"]
        depth = seen[-1] if len(seen) else (hi if g["dir"] > 0 else lo)
        filled = (hi - depth) / (hi - lo) if g["dir"] > 0 else (depth - lo) / (hi - lo)
        filled = float(min(max(filled, 0.0), 1.0))
        if filled >= 1.0:
            continue
        open_fvgs.append({"dir": g["dir"], "lo": float(lo), "hi": float(hi), "time": d.index[g["i"]],
                          "filled": filled, "tested": bool(g["touched"]),
                          "side": "above" if lo > price else "below" if hi < price else "inside"})
    open_fvgs.sort(key=lambda g: min(abs(g["lo"] - price), abs(g["hi"] - price)))

    # Liquidity pools: untaken swing points, and pairs within 0.15 ATR = equal highs/lows.
    pools = []
    for side, swings in (("high", found["open_swings_hi"]), ("low", found["open_swings_lo"])):
        ss = sorted(swings, key=lambda s: s["price"])
        used = set()
        for a in range(len(ss)):
            if a in used:
                continue
            group = [ss[a]]
            for b in range(a + 1, len(ss)):
                if abs(ss[b]["price"] - ss[a]["price"]) <= 0.15 * atr:
                    group.append(ss[b]); used.add(b)
            lvl = float(np.mean([g["price"] for g in group]))
            pools.append({"price": lvl, "side": side, "equal": len(group) > 1, "count": len(group)})
    pools = [p for p in pools if (p["side"] == "high" and p["price"] > price) or (p["side"] == "low" and p["price"] < price)]
    pools.sort(key=lambda p: abs(p["price"] - price))

    last_break = next((dict(e, time=d.index[e["i"]]) for e in reversed(found["events"])
                       if e["kind"] in ("bos", "choch")), None)
    return {"price": price, "atr": atr, "recent": recent, "open_fvgs": open_fvgs[:6], "pools": pools[:6],
            "trend": found["trend"], "last_break": last_break, "session": today}
