"""Does a pattern actually lead anywhere? Measured on ~50 sessions of 5-minute history.

The test for every pattern is the same "race": from the close of the bar where the pattern
completes, does price move 1 ATR (5-min) in the pattern's direction before it moves 1 ATR against
it, within the next hour? Ties inside one bar count as a loss (conservative). Only signals between
8:00 and 15:00 ET are counted, and nothing runs past 16:00 ET.

A symmetric race is a coin flip if the pattern means nothing, but markets drift, so each pattern
is compared with a *baseline*: the same race started from every bar in the same hours, in the same
direction mix. A pattern "has an edge" only if its 95% confidence interval sits entirely above
that baseline with at least 30 decided races. With ten patterns tested, expect one to look good by
luck now and then - which is why the interval, not the headline number, decides.

This module also builds the forward-looking tables: how far price typically travels from each
time of day until 16:00 (expected range and level-touch odds), and how often each "day type"
read has held up.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import collectors as col
from . import momentum, paths, patterns
from .instruments import Instrument, infer_tick

HORIZON_BARS = 12        # one hour of 5-min bars
RACE_ATR = 1.0
WINDOW = (time(8, 0), time(15, 0))
FLAT = time(16, 0)
MIN_DECIDED = 30
VERDICT_Z = 2.58          # 99% interval for the verdict: ~10 patterns per market get tested
CACHE_VERSION = 5


def wilson(wins: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


class Bars:
    """Numpy views of the prepared bars, built once so thousands of races stay fast."""

    def __init__(self, d: pd.DataFrame):
        self.H, self.L, self.C = (d[c].to_numpy(float) for c in ("High", "Low", "Close"))
        self.atr = d["atr"].to_numpy(float)
        tday = d["tday"].to_numpy()
        before_flat = np.array([t < FLAT for t in d.index.time])
        # last index (exclusive) each bar's race may run to: same session, before 16:00
        n = len(d)
        self.limit = np.empty(n, dtype=int)
        nxt = n
        for i in range(n - 1, -1, -1):
            if i + 1 < n and (tday[i + 1] != tday[i] or not before_flat[i + 1]):
                nxt = i + 1
            self.limit[i] = nxt


def race(b: Bars, i: int, direction: int, k: float = RACE_ATR, horizon: int = HORIZON_BARS):
    """+1 win, -1 loss, 0 neither; plus the result in R (1R = k ATR) when time runs out."""
    atr = b.atr[i]
    if not atr or atr != atr:
        return None
    end = min(b.limit[i], i + 1 + horizon)
    if end <= i + 1:
        return None
    entry = b.C[i]
    hi, lo = b.H[i + 1:end], b.L[i + 1:end]
    if direction > 0:
        win, loss = hi >= entry + k * atr, lo <= entry - k * atr
    else:
        win, loss = lo <= entry - k * atr, hi >= entry + k * atr
    w = int(np.argmax(win)) if win.any() else None
    l_ = int(np.argmax(loss)) if loss.any() else None
    if w is not None and (l_ is None or w < l_):
        return 1, 1.0
    if l_ is not None:
        return -1, -1.0
    return 0, float((b.C[end - 1] - entry) * direction / (k * atr))


def _in_window(t: datetime) -> bool:
    return WINDOW[0] <= t.time() <= WINDOW[1]


def pattern_stats(d: pd.DataFrame, events: List[Dict], reads: Optional[Dict[str, List[Dict]]] = None) -> Dict:
    b = Bars(d)
    idx = [i for i in range(len(d)) if _in_window(d.index[i])]
    base = {}
    for direction in (1, -1):
        w = l_ = 0
        for i in idx[::2]:  # every other bar is plenty and halves the work
            r = race(b, i, direction)
            if r:
                w += r[0] == 1
                l_ += r[0] == -1
        base[direction] = w / (w + l_) if w + l_ else 0.5

    def summarize(evs, label):
        wins = losses = 0
        rs, longs = [], 0
        for e in evs:
            r = race(b, e["i"], e["dir"])
            if not r:
                continue
            wins += r[0] == 1
            losses += r[0] == -1
            rs.append(r[1])
            longs += e["dir"] > 0
        decided = wins + losses
        total = len(rs)
        baseline = (longs * base[1] + (total - longs) * base[-1]) / total if total else 0.5
        lo, hi = wilson(wins, decided)
        vlo, vhi = wilson(wins, decided, VERDICT_Z)
        if decided < MIN_DECIDED:
            verdict = "too_few"
        elif vlo > baseline:
            verdict = "edge"
        elif vhi < baseline:
            verdict = "negative"
        else:
            verdict = "none"
        return {"label": label, "events": total, "decided": decided, "wins": wins,
                "win_rate": wins / decided if decided else None, "ci": [lo, hi], "ci99": [vlo, vhi],
                "baseline": baseline, "expectancy_r": float(np.mean(rs)) if rs else None, "verdict": verdict}

    out = {}
    for kind in sorted(set(e["kind"] for e in events)):
        evs = [e for e in events if e["kind"] == kind and _in_window(d.index[e["i"]])]
        out[kind] = summarize(evs, patterns.LABELS[kind])
        out[kind]["with_vwap"] = summarize([e for e in evs if e["with_vwap"]], "with VWAP side")
        out[kind]["against_vwap"] = summarize([e for e in evs if not e["with_vwap"]], "against VWAP side")
    read_out = {k: summarize([e for e in evs if _in_window(d.index[e["i"]])], k) for k, evs in (reads or {}).items()}
    return {"patterns": out, "reads": read_out, "baseline": {"long": base[1], "short": base[-1]}}


def excursion_tables(d: pd.DataFrame) -> Dict[str, Dict[str, List[float]]]:
    """For each 5-min time slot: how far price went up and down from there until 16:00 ET, in
    daily-ATR units, on every past session. Drives expected range and level-touch odds."""
    tables: Dict[str, Dict[str, List[float]]] = {}
    for _, s in d.groupby("tday"):
        s = s[[x < FLAT for x in s.index.time]]
        if len(s) < 20:
            continue
        datr = s["datr"].iat[0]
        if not datr or datr != datr:
            continue
        H, L, C = s["High"].to_numpy(float), s["Low"].to_numpy(float), s["Close"].to_numpy(float)
        fut_hi = np.maximum.accumulate(H[::-1])[::-1]
        fut_lo = np.minimum.accumulate(L[::-1])[::-1]
        for j, t in enumerate(s.index):
            if j + 1 >= len(s) or not (time(6, 0) <= t.time() < FLAT):
                continue
            key = t.strftime("%H:%M")
            row = tables.setdefault(key, {"up": [], "down": []})
            row["up"].append(round(float((fut_hi[j + 1] - C[j]) / datr), 4))
            row["down"].append(round(float((C[j] - fut_lo[j + 1]) / datr), 4))
    return tables


def day_type(s: pd.DataFrame) -> Dict:
    """Classifies the session so far (bars of one trading day up to now)."""
    rth = s[[x >= time(8, 0) for x in s.index.time]]
    if len(rth) < 6:
        return {"type": "early", "crosses": 0, "dist_atr": 0.0}
    tail = rth.iloc[-24:]
    side = np.sign((tail["Close"] - tail["vwap"]).to_numpy())
    side = side[side != 0]
    crosses = int((np.diff(side) != 0).sum()) if len(side) > 1 else 0
    atr = float(s["atr"].iat[-1]) or 1.0
    dist = float((s["Close"].iat[-1] - s["vwap"].iat[-1]) / atr)
    if crosses <= 2 and abs(dist) >= 1.0:
        kind = "trend_up" if dist > 0 else "trend_down"
    elif crosses >= 5 or abs(dist) < 0.5:
        kind = "rotational"
    else:
        kind = "developing"
    return {"type": kind, "crosses": crosses, "dist_atr": round(dist, 2)}


def day_type_stats(d: pd.DataFrame) -> Dict:
    """How often price kept moving away from VWAP into the 15:55 close, by day type read at
    10:30, 11:30, 12:30 and 13:30 ET. 'Continued' = moved at least 0.1 daily ATR further in the
    direction of its VWAP side."""
    counts: Dict[str, List[int]] = {}
    for _, s in d.groupby("tday"):
        datr = s["datr"].iat[0]
        if not datr or datr != datr:
            continue
        closes = s[[x <= time(15, 55) for x in s.index.time]]
        if not len(closes) or closes.index[-1].time() < time(15, 30):
            continue
        last = float(closes["Close"].iat[-1])
        for check in (time(10, 30), time(11, 30), time(12, 30), time(13, 30)):
            upto = s[[x <= check for x in s.index.time]]
            if not len(upto) or upto.index[-1].time() < check:
                continue
            dt = day_type(upto)["type"]
            if dt == "early":
                continue
            px, vw = float(upto["Close"].iat[-1]), float(upto["vwap"].iat[-1])
            direction = 1 if px >= vw else -1
            cont = (last - px) * direction >= 0.1 * datr
            for key in ("all", dt.replace("_up", "").replace("_down", "")):
                c = counts.setdefault(key, [0, 0])
                c[0] += int(cont)
                c[1] += 1
    return {k: {"continued": v[0], "n": v[1], "rate": v[0] / v[1] if v[1] else None,
                "ci": list(wilson(v[0], v[1]))} for k, v in counts.items()}


def history_5m(ticker: str) -> pd.DataFrame:
    """Yahoo only serves 60 days of 5-min bars, so every download is merged into a local file.
    The sample - and the confidence in every verdict - grows the longer you use the app."""
    safe = "".join(ch if ch.isalnum() else "_" for ch in ticker)
    path = paths.HOME / "edge" / f"{safe}_5m.csv"
    fresh = col.bars(ticker, "60d", "5m")
    frames = [fresh]
    if path.exists():
        old = pd.read_csv(path, index_col=0)
        old.index = pd.to_datetime(old.index, utc=True).tz_convert(col.ET)
        frames.insert(0, old)
    out = pd.concat([f for f in frames if len(f)])
    if not len(out):
        return out
    out = out[~out.index.duplicated(keep="last")].sort_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path)
    return out


def _cache_path(ticker: str):
    safe = "".join(ch if ch.isalnum() else "_" for ch in ticker)
    return paths.HOME / "edge" / f"{safe}.json"


def compute(inst: Instrument) -> Dict:
    df = history_5m(inst.data_ticker)
    if df.empty:
        raise RuntimeError(f"No history for {inst.data_ticker}")
    d = patterns.prepare(df)
    tick = inst.tick_size if inst.tick_size > 0 else infer_tick(float(d["Close"].iat[-1]), inst.asset_class)
    found = patterns.detect(d, equity=inst.asset_class in ("equity", "stock"), tick=tick)
    stats = pattern_stats(d, found["events"], momentum.read_events(d))
    last_datr = float(d["datr"].iat[-1]) if d["datr"].iat[-1] == d["datr"].iat[-1] else None
    return {"version": CACHE_VERSION, "ticker": inst.data_ticker, "computed": date.today().isoformat(),
            "datr": last_datr,
            "sessions": int(d["tday"].nunique()), "from": str(d.index[0].date()), "to": str(d.index[-1].date()),
            "race": f"{RACE_ATR:g} ATR (5-min) either way within {HORIZON_BARS * 5} min",
            **stats, "excursions": excursion_tables(d), "day_types": day_type_stats(d)}


def load(inst: Instrument, refresh: bool = False) -> Dict:
    """Cached per contract per day (micros share their parent's history)."""
    path = _cache_path(inst.data_ticker)
    if path.exists() and not refresh:
        try:
            cached = json.loads(path.read_text())
            if cached.get("computed") == date.today().isoformat() and cached.get("version") == CACHE_VERSION:
                return cached
        except (ValueError, OSError):
            pass
    out = compute(inst)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def touch_odds(edge: Dict, slot: str, distance: float, datr: float) -> Optional[Dict]:
    """Share of past sessions that, from this time of day, reached a level this far away by 16:00."""
    row = _nearest_slot(edge["excursions"], slot)
    if row is None or not datr:
        return None
    z = abs(distance) / datr
    series = row["up"] if distance > 0 else row["down"]
    if len(series) < 10:
        return None
    hits = sum(1 for x in series if x >= z)
    return {"p": hits / len(series), "n": len(series)}


def remaining_move(edge: Dict, slot: str, datr: float) -> Optional[Dict]:
    row = _nearest_slot(edge["excursions"], slot)
    if row is None or not datr or len(row["up"]) < 10:
        return None
    up, dn = np.array(row["up"]) * datr, np.array(row["down"]) * datr
    return {"up_median": float(np.median(up)), "down_median": float(np.median(dn)),
            "up_p80": float(np.percentile(up, 80)), "down_p80": float(np.percentile(dn, 80)), "n": len(up)}


def _nearest_slot(tables: Dict, slot: str):
    if slot in tables:
        return tables[slot]
    if not tables:
        return None
    hh, mm = map(int, slot.split(":"))
    target = hh * 60 + mm
    best = min(tables, key=lambda k: abs(int(k[:2]) * 60 + int(k[3:]) - target))
    if abs(int(best[:2]) * 60 + int(best[3:]) - target) > 15:
        return None
    return tables[best]
