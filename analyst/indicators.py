"""Deterministic indicators computed from raw bars. No AI here either."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Dict, Optional

import pandas as pd

from .collectors import ET

RTH_OPEN = time(9, 30)


def trading_day(ts: datetime) -> date:
    """CME trading day: 6:00 p.m. ET belongs to the next calendar day's session."""
    return (ts.astimezone(ET) + timedelta(hours=6)).date()


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["Close"].shift()
    return pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)


def base(df: pd.DataFrame, atr_n: int = 14) -> pd.DataFrame:
    """The columns every intraday module shares, computed once: CME trading day, ATR, session VWAP
    (resets at 6 p.m. ET, TradingView's default for CME futures) and EMA 9/20/21."""
    d = df.copy()
    d["tday"] = (d.index + timedelta(hours=6)).date
    d["atr"] = _true_range(d).ewm(alpha=1 / atr_n, adjust=False).mean()
    typical = (d["High"] + d["Low"] + d["Close"]) / 3
    pv = (typical * d["Volume"]).groupby(d["tday"]).cumsum()
    vol = d["Volume"].groupby(d["tday"]).cumsum()
    d["vwap"] = (pv / vol.where(vol > 0)).fillna(typical)
    for n in (9, 20, 21):
        d[f"ema{n}"] = _ema(d["Close"], n)
    return d


def _rsi(s: pd.Series, n: int = 14) -> float:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up.iloc[-1] / dn.iloc[-1] if dn.iloc[-1] else float("inf")
    return float(100 - 100 / (1 + rs))


def _atr(df: pd.DataFrame, n: int = 14) -> float:
    return float(_true_range(df).ewm(alpha=1 / n, adjust=False).mean().iloc[-1])


def intraday(df: pd.DataFrame, rth: bool) -> Dict:
    """Session levels and momentum from 5-minute bars that already went through base()."""
    days = sorted(df["tday"].unique())
    cur = df[df["tday"] == days[-1]]
    prev = df[df["tday"] == days[-2]] if len(days) > 1 else None
    last = df.iloc[-1]
    out: Dict[str, Optional[float]] = {
        "last_price": float(last["Close"]),
        "last_bar_time": df.index[-1],
        "session_date": days[-1],
        "session_high": float(cur["High"].max()),
        "session_low": float(cur["Low"].min()),
        "session_open": float(cur["Open"].iloc[0]),
    }

    out["vwap"] = float(cur["vwap"].iloc[-1]) if cur["Volume"].sum() > 0 else None

    if prev is not None and len(prev):
        out.update(prior_high=float(prev["High"].max()), prior_low=float(prev["Low"].min()),
                   prior_close=float(prev["Close"].iloc[-1]))
        out["change_pct"] = (out["last_price"] / out["prior_close"] - 1) * 100
    else:
        out.update(prior_high=None, prior_low=None, prior_close=None, change_pct=None)

    if rth:  # overnight range and opening range only mean something for index futures
        on = cur[cur.index.time < RTH_OPEN]
        out["overnight_high"] = float(on["High"].max()) if len(on) else None
        out["overnight_low"] = float(on["Low"].min()) if len(on) else None
        orng = cur[(cur.index.time >= RTH_OPEN) & (cur.index.time < time(10, 0))]
        out["opening_range_high"] = float(orng["High"].max()) if len(orng) >= 6 else None
        out["opening_range_low"] = float(orng["Low"].min()) if len(orng) >= 6 else None

    closes = df["Close"]
    for n in (9, 20, 21):
        out[f"ema{n}"] = float(last[f"ema{n}"])
    # MACD (12, 26, 9)
    macd = _ema(closes, 12) - _ema(closes, 26)
    sig = _ema(macd, 9)
    out["macd"], out["macd_signal"] = float(macd.iloc[-1]), float(sig.iloc[-1])
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    # Bollinger Bands (20, 2)
    mid, sd = closes.rolling(20).mean().iloc[-1], closes.rolling(20).std().iloc[-1]
    out["bb_mid"], out["bb_upper"], out["bb_lower"] = float(mid), float(mid + 2 * sd), float(mid - 2 * sd)
    width = out["bb_upper"] - out["bb_lower"]
    out["bb_pctb"] = float((closes.iloc[-1] - out["bb_lower"]) / width) if width else None
    out["rsi14"] = _rsi(closes)
    out["atr14_5m"] = float(last["atr"])

    # Relative volume: last 30 min vs the same 30-minute window on prior sessions.
    window = cur.iloc[-6:]
    if len(window) == 6 and window["Volume"].sum() > 0:
        start_t, end_t = window.index[0].time(), window.index[-1].time()
        past = []
        for d in days[:-1]:
            day = df[df["tday"] == d]
            sl = day[(day.index.time >= start_t) & (day.index.time <= end_t)]
            if len(sl) >= 4:
                past.append(sl["Volume"].sum())
        avg = sum(past) / len(past) if past else 0
        out["rel_volume_30m"] = float(window["Volume"].sum() / avg) if avg else None
    else:
        out["rel_volume_30m"] = None
    return out


def daily(df: pd.DataFrame) -> Dict:
    """Higher-timeframe trend from daily bars."""
    c = df["Close"]
    return {
        "sma20": float(c.rolling(20).mean().iloc[-1]),
        "sma50": float(c.rolling(50).mean().iloc[-1]),
        "sma200": float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else None,
        "atr14_daily": _atr(df),
        "change_5d_pct": float((c.iloc[-1] / c.iloc[-6] - 1) * 100) if len(c) > 6 else None,
    }


def context_change(df: pd.DataFrame) -> Optional[Dict]:
    """Change of a context market vs its prior session close."""
    if df.empty:
        return None
    tdays = pd.Series((df.index + timedelta(hours=6)).date, index=df.index)
    days = sorted(tdays.unique())
    if len(days) < 2:
        return None
    prior_close = float(df[tdays == days[-2]]["Close"].iloc[-1])
    last = float(df["Close"].iloc[-1])
    return {"last": last, "prior_close": prior_close, "change_pct": (last / prior_close - 1) * 100,
            "as_of": df.index[-1]}
