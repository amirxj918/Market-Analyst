"""What price is doing right now - the last hour or so, not the whole session.

The session lean answers "who has won the day since the 6 p.m. ET Globex open?" Its anchors
(session VWAP, change vs prior close, daily trend) move slowly, so a 150-point selloff inside an up
day barely touches them. This read looks only at recent bars:

- Last hour: close now vs close 12 bars (60 min) ago, in 5-min ATRs.
- Fast EMAs: EMA 9 vs EMA 21 on 5-min closes.
- Swing structure: the last two swing highs and lows in the past 3 hours (lower highs and lower
  lows = sellers in control, higher highs and higher lows = buyers).
- Range position: where price sits inside the last 3 hours' range (bottom third / top third).

Each votes +1, -1 or 0, so the read runs from -4 to +4.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

HOUR = 12           # 5-min bars
WINDOW = 36         # 3 hours
PIVOT_K = 2         # bars each side that make a swing point (confirmed 2 bars later)
MOVE_ATR = 1.0
DEAD_ZONE = 0.15    # x ATR, same as the session lean
RANGE_MIN_ATR = 3.0

EXPLAIN = {
    "Last hour": ("Did price rise or fall over the past 60 minutes? A big drop inside an up day shows up "
                  "here long before it moves the session numbers.",
                  "Close now minus close 12 bars ago, in 5-min ATRs. +1 at +1 ATR or more, -1 at -1 ATR or "
                  "less. Only counts bars from the same trading day."),
    "Fast EMAs": ("Compares a fast average (last ~45 min) with a slower one (~105 min). Fast below slow "
                  "means short-term momentum has turned down.",
                  "EMA 9 vs EMA 21 on 5-min closes with a 0.15x ATR dead zone. Whipsaws in ranges, so it's "
                  "one vote of four."),
    "Swing structure": ("Are the bounces getting weaker and the dips getting deeper (lower highs, lower "
                        "lows)? That's sellers taking control, even if the day is still green.",
                        "Swing points need 2 lower bars on each side. Compares the last two swing highs and "
                        "the last two swing lows from the past 3 hours: LH + LL = -1, HH + HL = +1, mixed = 0."),
    "Range position": ("Where price sits inside the last 3 hours' range. Pinned near the bottom after a "
                       "drop means sellers still have it.",
                       "(close - 3h low) / (3h high - 3h low). Bottom third = -1, top third = +1. Needs the "
                       "range to be at least 3 ATRs wide, otherwise it's chop and votes 0."),
}


def _pivots(H: np.ndarray, L: np.ndarray, tday: np.ndarray):
    n, k = len(H), PIVOT_K
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    for j in range(k, n - k):
        if tday[j - k] != tday[j + k]:
            continue
        seg_h, seg_l = H[j - k:j + k + 1], L[j - k:j + k + 1]
        ph[j] = H[j] == seg_h.max() and (seg_h == H[j]).sum() == 1
        pl[j] = L[j] == seg_l.min() and (seg_l == L[j]).sum() == 1
    return ph, pl


def votes(d: pd.DataFrame) -> pd.DataFrame:
    """Per-bar votes for every bar of prepared 5-min data (patterns.prepare). Uses only past bars."""
    H, L, C = (d[c].to_numpy(float) for c in ("High", "Low", "Close"))
    atr = d["atr"].to_numpy(float)
    e9, e21 = d["ema9"].to_numpy(float), d["ema21"].to_numpy(float)
    tday = d["tday"].to_numpy()
    n = len(d)
    ph, pl = _pivots(H, L, tday)
    out = np.zeros((n, 4), dtype=int)
    hi_list: List[int] = []
    lo_list: List[int] = []
    for i in range(n):
        a = atr[i] if atr[i] == atr[i] and atr[i] > 0 else None
        if i and tday[i] != tday[i - 1]:
            hi_list, lo_list = [], []
        j = i - PIVOT_K                      # pivots confirm PIVOT_K bars late
        if j >= 0 and tday[j] == tday[i]:
            if ph[j]: hi_list.append(j)
            if pl[j]: lo_list.append(j)
        if a is None:
            continue
        # last hour
        if i >= HOUR and tday[i - HOUR] == tday[i]:
            m = (C[i] - C[i - HOUR]) / a
            out[i, 0] = 1 if m >= MOVE_ATR else -1 if m <= -MOVE_ATR else 0
        # fast EMAs
        dz = DEAD_ZONE * a
        out[i, 1] = 1 if e9[i] > e21[i] + dz else -1 if e9[i] < e21[i] - dz else 0
        # swing structure (pivots from the last 3 hours)
        hs = [x for x in hi_list if x > i - WINDOW][-2:]
        ls = [x for x in lo_list if x > i - WINDOW][-2:]
        if len(hs) == 2 and len(ls) == 2:
            hh, hl = H[hs[1]] > H[hs[0]], L[ls[1]] > L[ls[0]]
            lh, ll = H[hs[1]] < H[hs[0]], L[ls[1]] < L[ls[0]]
            out[i, 2] = 1 if hh and hl else -1 if lh and ll else 0
        # range position
        start = i - WINDOW + 1
        while start < 0 or tday[start] != tday[i]:
            start += 1
        rh, rl = H[start:i + 1].max(), L[start:i + 1].min()
        if rh - rl >= RANGE_MIN_ATR * a:
            pos = (C[i] - rl) / (rh - rl)
            out[i, 3] = 1 if pos >= 2 / 3 else -1 if pos <= 1 / 3 else 0
    return pd.DataFrame(out, index=d.index, columns=list(EXPLAIN))


def read(d: pd.DataFrame, dp: int = 2) -> Dict:
    """The right-now read on the latest bar, with plain-English reasons."""
    v = votes(d.iloc[-WINDOW * 3:]).iloc[-1]
    i = len(d) - 1
    C, H, L = d["Close"].to_numpy(float), d["High"].to_numpy(float), d["Low"].to_numpy(float)
    atr = float(d["atr"].iat[-1])
    tday = d["tday"].to_numpy()
    fmt = lambda x: f"{x:,.{dp}f}"  # noqa: E731
    start = max(0, i - WINDOW + 1)
    while tday[start] != tday[i]:
        start += 1
    rh, rl = H[start:].max(), L[start:].min()
    hi_t = d.index[start + int(np.argmax(H[start:]))]
    lo_t = d.index[start + int(np.argmin(L[start:]))]
    why = {}
    if i >= HOUR and tday[i - HOUR] == tday[i]:
        m = C[i] - C[i - HOUR]
        why["Last hour"] = f"{'+' if m >= 0 else '−'}{fmt(abs(m))} pts in 60 min ({m / atr:+.1f} ATR)"
    else:
        why["Last hour"] = "not enough bars yet today"
    e9, e21 = float(d["ema9"].iat[-1]), float(d["ema21"].iat[-1])
    why["Fast EMAs"] = {1: "EMA 9 above EMA 21", -1: "EMA 9 below EMA 21", 0: "EMA 9 and 21 flat/crossing"}[int(v["Fast EMAs"])]
    why["Swing structure"] = {1: "higher highs and higher lows", -1: "lower highs and lower lows",
                              0: "no clean sequence of swings"}[int(v["Swing structure"])]
    pos = (C[i] - rl) / (rh - rl) if rh > rl else 0.5
    why["Range position"] = (f"{pos:.0%} of the 3-hour range ({fmt(rl)}–{fmt(rh)})"
                             + ("" if rh - rl >= RANGE_MIN_ATR * atr else ", range too tight to count"))
    comps = [{"name": k, "vote": int(v[k]), "why": why[k], "basics": EXPLAIN[k][0], "pro": EXPLAIN[k][1]}
             for k in EXPLAIN]
    total = sum(c["vote"] for c in comps)
    lean = "bullish" if total >= 2 else "bearish" if total <= -2 else "neutral"
    off_high, off_low = rh - C[i], C[i] - rl
    return {"lean": lean, "score": total, "max_score": len(comps), "components": comps,
            "off_high": float(off_high), "off_low": float(off_low),
            "high_3h": float(rh), "high_3h_time": hi_t.strftime("%H:%M"),
            "low_3h": float(rl), "low_3h_time": lo_t.strftime("%H:%M")}


def read_events(d: pd.DataFrame) -> Dict[str, List[Dict]]:
    """Every moment a read turned, as race events for edge.py: does following it pay?

    - session: VWAP side and change vs prior close agree (the part of the session lean that history
      can replay; daily trend and other markets aren't in the 5-min file);
    - now: the right-now read at +2/-2 or beyond;
    - agree: both point the same way;
    - mixed: they point opposite ways, raced in the session's direction.
    Only the first bar of each run counts, so one long trend isn't scored as hundreds of signals.
    """
    s = votes(d).sum(axis=1).to_numpy()
    C, vw, atr = d["Close"].to_numpy(float), d["vwap"].to_numpy(float), d["atr"].to_numpy(float)
    ch = (C / d["prior_close"].to_numpy(float) - 1) * 100
    dz = DEAD_ZONE * atr
    sess = (np.where(C > vw + dz, 1, np.where(C < vw - dz, -1, 0))
            + np.where(ch > 0.05, 1, np.where(ch < -0.05, -1, 0)))
    sess_dir = np.where(sess >= 2, 1, np.where(sess <= -2, -1, 0))
    now_dir = np.where(s >= 2, 1, np.where(s <= -2, -1, 0))
    states = {
        "session": sess_dir,
        "now": now_dir,
        "agree": np.where(sess_dir * now_dir > 0, sess_dir, 0),
        "mixed": np.where(sess_dir * now_dir < 0, sess_dir, 0),
    }
    out: Dict[str, List[Dict]] = {}
    for k, st in states.items():
        prev = np.concatenate([[0], st[:-1]])
        out[k] = [{"i": int(i), "dir": int(st[i])} for i in np.nonzero((st != 0) & (st != prev))[0]]
    return out
