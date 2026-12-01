"""Prediction log. Every brief's lean is saved so you can score the analyst honestly later."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List

from . import collectors as col
from . import paths

DB = paths.DB


def _conn() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS briefs (
        id INTEGER PRIMARY KEY, symbol TEXT, data_ticker TEXT, bar_time TEXT, price REAL,
        rule_lean TEXT, rule_score INTEGER, rule_max INTEGER, ai_lean TEXT, ai_confidence TEXT,
        payload TEXT)""")
    return c


def log(snap: Dict, data_ticker: str, ai: Dict = None) -> None:
    """Skips stale data (market closed) so weekend runs don't pollute the score."""
    if snap["data_age_min"] > 30:
        return
    brief = (ai or {}).get("brief") or {}
    with _conn() as c:
        c.execute("INSERT INTO briefs (symbol, data_ticker, bar_time, price, rule_lean, rule_score, rule_max, "
                  "ai_lean, ai_confidence, payload) VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (snap["symbol"], data_ticker, snap["data_as_of"], snap["facts"]["price"]["value"],
                   snap["signal"]["lean"], snap["signal"]["score"], snap["signal"]["max_score"],
                   brief.get("lean"), brief.get("confidence"), json.dumps({"snap": {k: v for k, v in snap.items() if k not in ("series", "edge", "overlays")}, "ai": ai}, default=str)))


def score(horizon_min: int = 60) -> Dict:
    """Did price move the way the lean said, `horizon_min` minutes later?"""
    with _conn() as c:
        rows = c.execute("SELECT symbol, data_ticker, bar_time, price, rule_lean, ai_lean FROM briefs").fetchall()
    bars_cache: Dict[str, object] = {}
    results: Dict[str, List[float]] = {}
    pending = 0
    for sym, tkr, bar_time, price, rule_lean, ai_lean in rows:
        t0 = datetime.fromisoformat(bar_time)
        target = t0 + timedelta(minutes=horizon_min)
        if target > datetime.now(col.ET) - timedelta(minutes=20):
            pending += 1
            continue
        if tkr not in bars_cache:
            bars_cache[tkr] = col.bars(tkr, "60d", "5m")
        df = bars_cache[tkr]
        later = df[df.index >= target]
        # Ignore outcomes that would land after the 4:10 p.m. flat deadline or across a session gap.
        if later.empty or later.index[0] - target > timedelta(minutes=15):
            continue
        move = float(later["Close"].iloc[0]) - price
        for who, lean in (("rule", rule_lean), ("ai", ai_lean)):
            if lean in ("bullish", "bearish"):
                hit = (move > 0) if lean == "bullish" else (move < 0)
                results.setdefault(f"{who}:{sym}", []).append(1.0 if hit else 0.0)
    summary = {k: {"calls": len(v), "hit_rate": sum(v) / len(v)} for k, v in sorted(results.items())}
    return {"horizon_min": horizon_min, "by_source": summary, "pending": pending, "total_logged": len(rows)}


# ---------- setup signals ----------

def _sig_conn() -> sqlite3.Connection:
    c = _conn()
    c.execute("""CREATE TABLE IF NOT EXISTS signals (
        id INTEGER PRIMARY KEY, symbol TEXT, data_ticker TEXT, bar_time TEXT, side INTEGER,
        entry REAL, stop REAL, target REAL, UNIQUE(symbol, bar_time))""")
    return c


def log_signal(symbol: str, data_ticker: str, bar_time: datetime, plan: Dict) -> bool:
    """Save a live setup trigger once. Returns False if it was already logged."""
    with _sig_conn() as c:
        cur = c.execute("INSERT OR IGNORE INTO signals (symbol, data_ticker, bar_time, side, entry, stop, target) "
                        "VALUES (?,?,?,?,?,?,?)", (symbol, data_ticker, bar_time.isoformat(), plan["side"],
                                                   plan["entry"], plan["stop"], plan["target"]))
        return cur.rowcount > 0


def score_signals() -> Dict:
    """Replays each logged signal on 1-minute bars: did the stop or the target come first?"""
    from . import backtest, setups
    from .instruments import get
    with _sig_conn() as c:
        rows = c.execute("SELECT symbol, data_ticker, bar_time, side, entry, stop, target FROM signals").fetchall()
    frames: Dict[str, object] = {}
    out: Dict[str, Dict] = {}
    for sym, tkr, bar_time, side, entry, stop, target in rows:
        if tkr not in frames:
            frames[tkr] = setups.prepare(col.history_1m(tkr))
        d = frames[tkr]
        later = d.index.searchsorted(datetime.fromisoformat(bar_time), side="right")
        s = out.setdefault(sym, {"signals": 0, "target": 0, "stop": 0, "other": 0, "open": 0, "r": 0.0})
        s["signals"] += 1
        if later >= len(d):
            s["open"] += 1
            continue
        r = backtest.resolve(d, later, side, entry, stop, target, get(sym))
        if r["how"] == "open":
            s["open"] += 1
            continue
        key = r["how"] if r["how"] in ("target", "stop") else "other"
        s[key] += 1
        s["r"] += (r["exit"] - entry) * side / abs(entry - stop)
    for s in out.values():
        done = s["signals"] - s["open"]
        s["avg_r"] = s["r"] / done if done else None
        s["hit_rate"] = s["target"] / done if done else None
    return {"by_symbol": out, "total": len(rows)}
