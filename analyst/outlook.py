"""Where price could go from here - built from history, not guesses.

- Expected range: how far price typically travelled from this time of day until 16:00 ET on past
  sessions, scaled by today's daily ATR.
- Level odds: the share of past sessions that, from this time of day, reached a level this far
  away by 16:00. Applied to VWAP, prior-day and overnight levels, open fair value gaps and
  untouched liquidity.
- Day type: trending or rotational so far, with how often that read actually held into the close.
- Watch list: plain-language "if this, then that" notes built from the above.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from . import edge as edge_mod
from . import patterns as pat
from .instruments import Instrument

VERDICT_TEXT = {"edge": "has had an edge", "negative": "has done worse than chance",
                "none": "no proven edge", "too_few": "too few cases to judge"}

PLAYBOOK = {
    "trend_up": "Trending up: price has held above VWAP with few crosses. Playbook: buy pullbacks toward "
                "VWAP or the EMA20 rather than fading highs.",
    "trend_down": "Trending down: price has held below VWAP with few crosses. Playbook: sell bounces toward "
                  "VWAP or the EMA20 rather than buying lows.",
    "rotational": "Rotational: price keeps crossing VWAP. Playbook: fade the edges of the range back toward "
                  "VWAP; breakouts fail more often on days like this.",
    "developing": "Undecided: neither a clean trend nor a range yet. Playbook: wait for a break of the "
                  "morning range or a clear hold of one side of VWAP.",
    "early": "Too early to read the day type (needs about 30 minutes of trading after 8:00 ET).",
}


LEVEL_NAMES = (("vwap", "VWAP"), ("prior_high", "Prior session high"), ("prior_low", "Prior session low"),
               ("overnight_high", "Overnight high"), ("overnight_low", "Overnight low"),
               ("or_high", "Opening range high"), ("or_low", "Opening range low"),
               ("session_high", "Session high"), ("session_low", "Session low"))


def _fmt(x: float, dp: int) -> str:
    return f"{x:,.{dp}f}"


def build(inst: Instrument, d: pd.DataFrame, live: Dict, edge: Dict, facts: Dict, dp: int,
          now: Optional[Dict] = None) -> Dict:
    price = live["price"]
    last_t = d.index[-1]
    slot = last_t.strftime("%H:%M")
    datr = edge.get("datr") or (facts.get("atr_daily") or {}).get("value")
    out: Dict = {"slot": slot, "datr": datr, "sessions": edge.get("sessions")}

    # --- expected range for the rest of the session ---
    rm = edge_mod.remaining_move(edge, slot, datr) if datr else None
    if rm and last_t.time() < edge_mod.FLAT:
        out["range"] = {**rm, "up_to": price + rm["up_median"], "down_to": price - rm["down_median"]}

    # --- day type ---
    today = d[d["tday"] == d["tday"].iat[-1]]
    dt = edge_mod.day_type(today)
    hist = edge.get("day_types", {})
    key = dt["type"].replace("_up", "").replace("_down", "")
    dt["playbook"] = PLAYBOOK[dt["type"]]
    # The day type is measured against the session VWAP, which can sit far away after a big run.
    # Say so when the last hour or two is moving against it.
    against = {"trend_up": "bearish", "trend_down": "bullish"}.get(dt["type"])
    if now and against and now["lean"] == against:
        if dt["type"] == "trend_up":
            dt["pullback"] = (f"Pulling back right now: {_fmt(now['off_high'], dp)} pts off the {now['high_3h_time']} "
                              f"high of {_fmt(now['high_3h'], dp)}. The day still reads as trending up only because "
                              f"price is far above VWAP ({_fmt(facts['vwap']['value'], dp)}). In the playbook a "
                              f"pullback is the wait, not the buy: it's a buy only if it holds and turns back up.")
        else:
            dt["pullback"] = (f"Bouncing right now: {_fmt(now['off_low'], dp)} pts off the {now['low_3h_time']} "
                              f"low of {_fmt(now['low_3h'], dp)}. The day still reads as trending down only because "
                              f"price is far below VWAP ({_fmt(facts['vwap']['value'], dp)}). In the playbook a "
                              f"bounce is the wait, not the sell: it's a sell only if it stalls and turns back down.")
    dt["history"] = hist.get(key)
    dt["baseline"] = hist.get("all")
    h = dt["history"]
    if h and h.get("rate") is not None and dt["type"] not in ("early", "developing"):
        dt["advice"] = ("Take profits at targets rather than holding for the close." if h["rate"] < 0.4
                        else "Holding winners into the close has paid more often than usual.")
    out["day_type"] = dt

    # --- level odds ---
    cands: List[Dict] = []

    def add(name, level, kind):
        if level is None or level != level:
            return
        cands.append({"name": name, "level": float(level), "kind": kind})

    for k, name in LEVEL_NAMES:
        if k in facts:
            add(name, facts[k]["value"], "level")
    above = [g for g in live["open_fvgs"] if g["side"] == "above"][:2]
    below = [g for g in live["open_fvgs"] if g["side"] == "below"][:2]
    # Gaps are listed at their near edge (the full zone is in the fvg facts and on the chart).
    for g in above:
        add(f"{'Bullish' if g['dir'] > 0 else 'Bearish'} FVG", g["lo"], "fvg")
    for g in below:
        add(f"{'Bullish' if g['dir'] > 0 else 'Bearish'} FVG", g["hi"], "fvg")
    for p in live["pools"][:4]:
        what = ("Equal highs" if p["side"] == "high" else "Equal lows") if p["equal"] else \
               ("Swing high" if p["side"] == "high" else "Swing low")
        add(f"{what} (liquidity)", p["price"], "liquidity")

    # One list for every level: price, distance and (before 4 p.m.) the odds of trading there.
    levels = []
    seen = set()
    for c in cands:
        dist = c["level"] - price
        if abs(dist) < 1e-9 or round(c["level"], dp) in seen:
            continue
        seen.add(round(c["level"], dp))
        o = edge_mod.touch_odds(edge, slot, dist, datr) if datr and last_t.time() < edge_mod.FLAT else None
        levels.append({**c, "distance": dist, "p": o["p"] if o else None, "n": o["n"] if o else None})
    out["levels"] = sorted(levels, key=lambda o: -o["level"])
    odds = sorted((x for x in levels if x["p"] is not None), key=lambda o: abs(o["distance"]))
    out["odds"] = odds[:10]

    # --- patterns live right now, each with its measured track record on this contract ---
    stats = edge.get("patterns", {})
    recent = []
    for e in live["recent"]:
        s = stats.get(e["kind"], {})
        split = s.get("with_vwap" if e.get("with_vwap") else "against_vwap") or {}
        recent.append({"kind": e["kind"], "label": pat.LABELS[e["kind"]], "dir": e["dir"],
                       "time": e["time"].strftime("%H:%M"), "level": e.get("level"),
                       "with_vwap": e.get("with_vwap"), "stats": {k: s.get(k) for k in
                       ("win_rate", "decided", "baseline", "verdict", "ci", "expectancy_r")},
                       "split": {k: split.get(k) for k in ("win_rate", "decided", "verdict")}})
    out["recent"] = recent[-8:]

    # --- watch list: only what isn't already on screen elsewhere (levels and day type have their own) ---
    watch: List[str] = []
    eq = [p for p in live["pools"] if p["equal"]]
    if eq:
        p = eq[0]
        ks = stats.get("sweep_swing", {})
        rev = "back below" if p["side"] == "high" else "back above"
        watch.append(f"Equal {'highs' if p['side'] == 'high' else 'lows'} at {_fmt(p['price'], dp)}: a poke through "
                     f"that closes {rev} would be a sweep. Swing sweeps on {inst.symbol}: "
                     f"{_wr(ks)} ({VERDICT_TEXT.get(ks.get('verdict'), 'unmeasured')}).")
    for e in reversed(recent):
        s = e["stats"]
        if s.get("verdict") in ("edge", "negative"):
            way = "up" if e["dir"] > 0 else "down"
            watch.append(f"{e['label']} ({way}) at {e['time']}: on {inst.symbol} this {VERDICT_TEXT[s['verdict']]} — "
                         f"{_wr(s)} vs {s['baseline']:.0%} baseline over {s['decided']} cases.")
            break
    out["watch"] = watch
    return out


def _wr(s: Dict) -> str:
    if not s or s.get("win_rate") is None:
        return "no history"
    return f"{s['win_rate']:.0%} hit rate"

