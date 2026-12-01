"""Your setup as code: the VWAP pullback, on 1-minute bars. Pure arithmetic, no network, no AI.

Long (short is the mirror):
1. Bias: at least 8 of the last 10 closes above session VWAP, and EMA9 above EMA21.
2. Trigger: a bar dips to VWAP (low within a quarter ATR of it), then closes back above VWAP as a
   green candle.
3. Entry: the next bar's open.
4. Stop: below the last 5 bars' swing low plus 2 ticks, but never closer than 1.5x the 1-minute ATR.
5. Target: 1.5x the risk.
Only between 9:45 and 15:30 ET; skipped when one contract at that stop risks more than $100.

Session VWAP resets at 6 p.m. ET, matching TradingView's default anchor for CME futures.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import time, timedelta
from typing import Dict, List, Optional

import pandas as pd

from . import indicators
from .instruments import Instrument


@dataclass(frozen=True)
class Params:
    atr_n: int = 14
    stop_atr: float = 1.5          # minimum stop, in 1-minute ATRs
    zone_atr: float = 0.25         # how close to VWAP counts as a touch
    trend_bars: int = 10
    trend_min: int = 8             # closes on the bias side of VWAP, out of trend_bars
    ema_filter: bool = True
    swing_bars: int = 5
    swing_pad_ticks: int = 2
    target_r: float = 1.5
    risk_per_trade: float = 100.0
    start: time = time(9, 45)      # first 15 minutes after the open are skipped
    last_entry: time = time(15, 30)
    flat: time = time(15, 55)


def prepare(df: pd.DataFrame, p: Params = Params()) -> pd.DataFrame:
    """Adds session VWAP, ATR and EMAs to 1-minute OHLCV bars indexed in US/Eastern."""
    d = indicators.base(df, p.atr_n)
    above = (d["Close"] > d["vwap"]).astype(int).rolling(p.trend_bars).sum()
    below = (d["Close"] < d["vwap"]).astype(int).rolling(p.trend_bars).sum()
    long_bias = above >= p.trend_min
    short_bias = below >= p.trend_min
    if p.ema_filter:
        long_bias &= d["ema9"] > d["ema21"]
        short_bias &= d["ema9"] < d["ema21"]
    d["bias"] = 0
    d.loc[long_bias, "bias"] = 1
    d.loc[short_bias, "bias"] = -1
    zone = p.zone_atr * d["atr"]
    long_trig = long_bias & (d["Low"] <= d["vwap"] + zone) & (d["Close"] > d["vwap"]) & (d["Close"] > d["Open"])
    short_trig = short_bias & (d["High"] >= d["vwap"] - zone) & (d["Close"] < d["vwap"]) & (d["Close"] < d["Open"])
    t = d.index.time
    in_window = (t >= p.start) & (t <= p.last_entry)
    d["trigger"] = 0
    d.loc[long_trig & in_window, "trigger"] = 1
    d.loc[short_trig & in_window, "trigger"] = -1
    d["swing_low"] = d["Low"].rolling(p.swing_bars).min()
    d["swing_high"] = d["High"].rolling(p.swing_bars).max()
    return d


def levels(inst: Instrument, side: int, entry: float, swing: float, atr: float, p: Params = Params()) -> Optional[Dict]:
    """Stop, target and size for an entry. None when one contract would risk more than allowed."""
    pad = p.swing_pad_ticks * inst.tick_size
    structure = (entry - (swing - pad)) if side > 0 else ((swing + pad) - entry)
    dist = max(structure, p.stop_atr * atr)
    dist = round(math.ceil(dist / inst.tick_size - 1e-9) * inst.tick_size, 8)
    per_contract = dist * inst.point_value
    contracts = math.floor(p.risk_per_trade / per_contract + 1e-9) if per_contract > 0 else 0
    if contracts < 1:
        return None
    return {"side": side, "entry": entry, "stop": entry - side * dist, "target": entry + side * dist * p.target_r,
            "stop_points": dist, "contracts": contracts, "risk": contracts * per_contract,
            "stop_from": "swing" if structure >= p.stop_atr * atr else "atr"}


def current(inst: Instrument, df: pd.DataFrame, p: Params = Params(), now=None) -> Dict:
    """Read the latest completed bar: bias, whether the setup just triggered, and the plan if so."""
    d = prepare(df, p)
    if now is not None and d.index[-1] + timedelta(minutes=1) > now:
        d = d.iloc[:-1]   # the newest bar is still forming
    bar = d.iloc[-1]
    out = {"bar_time": d.index[-1], "price": float(bar["Close"]), "vwap": float(bar["vwap"]),
           "atr": float(bar["atr"]), "ema9": float(bar["ema9"]), "ema21": float(bar["ema21"]),
           "bias": int(bar["bias"]), "trigger": int(bar["trigger"]),
           "min_stop_points": round(math.ceil(p.stop_atr * bar["atr"] / inst.tick_size - 1e-9) * inst.tick_size, 8)}
    if out["trigger"]:
        side = out["trigger"]
        swing = bar["swing_low"] if side > 0 else bar["swing_high"]
        out["plan"] = levels(inst, side, float(bar["Close"]), float(swing), float(bar["atr"]), p)
    today = d[d["tday"] == bar["tday"]]
    out["today_triggers"] = [(ts, int(v)) for ts, v in today["trigger"].items() if v]
    return out


def triggers(d: pd.DataFrame) -> List[int]:
    """Row positions of trigger bars in a prepared frame."""
    return [i for i, v in enumerate(d["trigger"].to_numpy()) if v]
