"""Chart indicators ("studies"): a searchable library anyone can add to.

Every study is a plain Python function that takes 5-minute bars (a pandas DataFrame with Open, High,
Low, Close, Volume plus the shared `tday`, `atr` and `vwap` columns) and returns named pandas Series.
The decorator says how to draw them. No AI, no network.

Adding your own: drop a .py file into `analyst/plugins/` (to share it with everyone via a pull
request) or into `~/Library/Application Support/Futures Analyst/indicators/` (just for you):

    from analyst.studies import study, ema

    @study("ema_ribbon", "EMA ribbon", "Trend", params={"fast": 8, "slow": 34},
           keywords="moving average trend", about="Two EMAs; fast above slow = short-term uptrend.")
    def ema_ribbon(d, fast, slow):
        return {"Fast": ema(d["Close"], fast), "Slow": ema(d["Close"], slow)}

It shows up in the app's indicator search after a restart (or "Reload" in the picker). Plugin files
run as normal Python on your Mac, so only add files you trust.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import paths

REGISTRY: Dict[str, Dict] = {}
LOAD_ERRORS: List[str] = []
BUILTIN_PLUGINS = Path(__file__).resolve().parent / "plugins"
USER_PLUGINS = paths.HOME / "indicators"
_source = "built-in"


def study(id: str, name: str, category: str, *, pane: str = "sub", params: Optional[Dict] = None,
          keywords: str = "", about: str = "", hist: Iterable[str] = (), dots: Iterable[str] = (),
          fill: Sequence[Tuple[str, str]] = (), levels: Sequence[float] = (), range: Optional[Tuple] = None,
          autoscale: bool = True, candle_colors: bool = False, tracker: Optional[str] = None) -> Callable:
    """Register a study.

    pane: "price" draws on the candles, "sub" gets its own panel under the chart.
    hist / dots: names of outputs drawn as histogram bars or dots instead of lines.
    fill: pairs of outputs to shade between. levels: horizontal guide lines (e.g. 30 and 70 on RSI).
    range: fixed y-axis for a sub panel, e.g. (0, 100). autoscale=False keeps far-away price lines
    from squashing the candles. candle_colors: histogram bars take the candle's color (volume).
    tracker: id of the matching reading card in trackers.py, so picking one shows both.
    """
    def deco(fn: Callable) -> Callable:
        if id in REGISTRY:
            raise ValueError(f"indicator id '{id}' is already taken by {REGISTRY[id]['name']}")
        REGISTRY[id] = {"id": id, "name": name, "category": category, "pane": pane, "params": dict(params or {}),
                        "keywords": keywords, "about": about, "hist": list(hist), "dots": list(dots),
                        "fill": [list(p) for p in fill], "levels": list(levels),
                        "range": list(range) if range else None, "autoscale": autoscale,
                        "candle_colors": candle_colors, "tracker": tracker, "source": _source, "fn": fn}
        return fn
    return deco


# ---------- building blocks (also handy in plugins) ----------
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (RSI, ATR, ADX)."""
    return s.ewm(alpha=1 / n, adjust=False).mean()


def wma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n, min_periods=n).apply(lambda x: float(np.dot(x, w) / w.sum()), raw=True)


def true_range(d: pd.DataFrame) -> pd.Series:
    prev = d["Close"].shift()
    return pd.concat([d["High"] - d["Low"], (d["High"] - prev).abs(), (d["Low"] - prev).abs()], axis=1).max(axis=1)


def atr(d: pd.DataFrame, n: int = 14) -> pd.Series:
    return rma(true_range(d), n)


def highest(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).max()


def lowest(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).min()


def _rsi(c: pd.Series, n: int) -> pd.Series:
    delta = c.diff()
    up, down = rma(delta.clip(lower=0), n), rma(-delta.clip(upper=0), n)
    return _ratio_index(up, down)


def _ratio_index(pos: pd.Series, neg: pd.Series) -> pd.Series:
    """100 - 100 / (1 + pos/neg), with the edge cases spelled out: no losses = 100, no movement = 50."""
    out = 100 - 100 / (1 + pos / neg.where(neg > 0))
    out = out.mask((neg <= 0) & (pos > 0), 100.0)
    return out.mask((neg <= 0) & (pos <= 0), 50.0).where(pos.notna() & neg.notna())


# ---------- on the price chart ----------
@study("sma", "Simple moving average (SMA)", "Trend", pane="price", params={"length": 50},
       keywords="ma average trend 50 200", about="The average close of the last N bars. Price above a rising "
       "SMA is the classic definition of an uptrend.")
def _sma(d, length):
    return {f"SMA {length}": sma(d["Close"], length)}


@study("ema", "Exponential moving average (EMA)", "Trend", pane="price", params={"length": 20},
       keywords="ma average trend 9 20 21", about="Like the SMA but weights recent bars more, so it turns "
       "faster. Intraday traders watch the 9, 20 and 21 on 5-minute charts for pullbacks.")
def _ema(d, length):
    return {f"EMA {length}": ema(d["Close"], length)}


@study("wma", "Weighted moving average (WMA)", "Trend", pane="price", params={"length": 20},
       keywords="ma average linear weighted", about="Linearly weighted average: the newest bar counts N "
       "times, the oldest once.")
def _wma(d, length):
    return {f"WMA {length}": wma(d["Close"], length)}


@study("hma", "Hull moving average (HMA)", "Trend", pane="price", params={"length": 21},
       keywords="ma average hull fast smooth", about="A smoothed average with very little lag, built from "
       "weighted averages. Turns quickly; whipsaws more in chop.")
def _hma(d, length):
    half, root = max(1, length // 2), max(1, int(math.sqrt(length)))
    return {f"HMA {length}": wma(2 * wma(d["Close"], half) - wma(d["Close"], length), root)}


@study("vwap_bands", "VWAP standard deviation bands", "Levels", pane="price", params={"inner": 1.0, "outer": 2.0},
       keywords="vwap sigma deviation bands mean reversion", fill=[("Upper 1", "Lower 1")],
       about="Session VWAP with bands one and two standard deviations away. Price outside the outer band "
       "is stretched; trend days ride the inner band.")
def _vwap_bands(d, inner, outer):
    tp = (d["High"] + d["Low"] + d["Close"]) / 3
    g = d["tday"]
    v = d["Volume"]
    cv = v.groupby(g).cumsum().where(lambda x: x > 0)
    mean = (tp * v).groupby(g).cumsum() / cv
    var = (tp * tp * v).groupby(g).cumsum() / cv - mean ** 2
    sd = np.sqrt(var.clip(lower=0))
    vw = d["vwap"]
    return {"Upper 2": vw + outer * sd, "Upper 1": vw + inner * sd, "Lower 1": vw - inner * sd, "Lower 2": vw - outer * sd}


@study("bollinger", "Bollinger Bands", "Volatility", pane="price", params={"length": 20, "mult": 2.0},
       keywords="bb bands squeeze volatility deviation", fill=[("Upper", "Lower")], tracker="bollinger",
       about="A 20-bar average with bands two standard deviations above and below. Narrow bands = quiet "
       "market that often precedes a big move.")
def _bollinger(d, length, mult):
    basis = sma(d["Close"], length)
    sd = d["Close"].rolling(length, min_periods=length).std(ddof=0)
    return {"Upper": basis + mult * sd, "Basis": basis, "Lower": basis - mult * sd}


@study("keltner", "Keltner Channels", "Volatility", pane="price", params={"length": 20, "mult": 2.0, "atr_length": 10},
       keywords="kc channel atr envelope", fill=[("Upper", "Lower")],
       about="An EMA with bands set by ATR. Smoother than Bollinger Bands; closes outside the channel "
       "signal strong momentum.")
def _keltner(d, length, mult, atr_length):
    basis = ema(d["Close"], length)
    a = atr(d, atr_length)
    return {"Upper": basis + mult * a, "Basis": basis, "Lower": basis - mult * a}


@study("donchian", "Donchian Channels", "Volatility", pane="price", params={"length": 20},
       keywords="channel breakout turtle high low", fill=[("Upper", "Lower")],
       about="The highest high and lowest low of the last N bars. A close beyond the channel is a breakout "
       "(the Turtle traders' rule).")
def _donchian(d, length):
    up, lo = highest(d["High"], length), lowest(d["Low"], length)
    return {"Upper": up, "Middle": (up + lo) / 2, "Lower": lo}


@study("supertrend", "Supertrend", "Trend", pane="price", params={"length": 10, "mult": 3.0},
       keywords="trend stop trailing atr", about="A trailing line set by ATR that flips sides when price "
       "closes through it. Green below price = uptrend, red above = downtrend.")
def _supertrend(d, length, mult):
    H, L, C = (d[c].to_numpy(float) for c in ("High", "Low", "Close"))
    a = atr(d, length).to_numpy(float)
    hl2 = (H + L) / 2
    n = len(C)
    up_b, dn_b = hl2 - mult * a, hl2 + mult * a
    st = np.full(n, np.nan)
    trend = np.ones(n, int)
    for i in range(1, n):
        if C[i - 1] > up_b[i - 1]:
            up_b[i] = max(up_b[i], up_b[i - 1])
        if C[i - 1] < dn_b[i - 1]:
            dn_b[i] = min(dn_b[i], dn_b[i - 1])
        trend[i] = 1 if C[i] > dn_b[i - 1] else -1 if C[i] < up_b[i - 1] else trend[i - 1]
        st[i] = up_b[i] if trend[i] > 0 else dn_b[i]
    s = pd.Series(st, index=d.index)
    t = pd.Series(trend, index=d.index)
    return {"Up": s.where(t > 0), "Down": s.where(t < 0)}


@study("psar", "Parabolic SAR", "Trend", pane="price", params={"step": 0.02, "max_step": 0.2}, dots=["SAR"],
       keywords="sar stop and reverse trailing dots wilder", about="Dots that trail price and speed up as a "
       "trend extends. When price touches the dots, they flip to the other side.")
def _psar(d, step, max_step):
    H, L = d["High"].to_numpy(float), d["Low"].to_numpy(float)
    n = len(H)
    sar = np.full(n, np.nan)
    if n < 2:
        return {"SAR": pd.Series(sar, index=d.index)}
    up, af, ep, s = True, step, H[0], L[0]
    for i in range(1, n):
        s = s + af * (ep - s)
        if up:
            s = min(s, L[i - 1], L[i - 2] if i > 1 else L[i - 1])
            if L[i] < s:
                up, s, ep, af = False, ep, L[i], step
            elif H[i] > ep:
                ep, af = H[i], min(af + step, max_step)
        else:
            s = max(s, H[i - 1], H[i - 2] if i > 1 else H[i - 1])
            if H[i] > s:
                up, s, ep, af = True, ep, H[i], step
            elif L[i] < ep:
                ep, af = L[i], min(af + step, max_step)
        sar[i] = s
    return {"SAR": pd.Series(sar, index=d.index)}


@study("ichimoku", "Ichimoku Cloud", "Trend", pane="price", params={"conversion": 9, "base": 26, "span": 52},
       keywords="cloud kumo tenkan kijun senkou", fill=[("Span A", "Span B")], autoscale=False,
       about="Conversion and base lines plus a cloud projected 26 bars ahead. Price above the cloud = "
       "bullish backdrop, inside it = no trend.")
def _ichimoku(d, conversion, base, span):
    mid = lambda n: (highest(d["High"], n) + lowest(d["Low"], n)) / 2  # noqa: E731
    conv, basel = mid(conversion), mid(base)
    return {"Conversion": conv, "Base": basel, "Span A": ((conv + basel) / 2).shift(base),
            "Span B": mid(span).shift(base)}


@study("pivots", "Pivot points (classic)", "Levels", pane="price", params={}, autoscale=False,
       keywords="pivot floor trader support resistance r1 s1",
       about="Floor-trader levels from the prior session's high, low and close. P is the pivot; R1/R2 "
       "above and S1/S2 below are common reaction points.")
def _pivots(d):
    g = d.groupby("tday").agg(H=("High", "max"), L=("Low", "min"), C=("Close", "last")).shift(1)
    p = (g["H"] + g["L"] + g["C"]) / 3
    lv = pd.DataFrame({"R2": p + (g["H"] - g["L"]), "R1": 2 * p - g["L"], "P": p, "S1": 2 * p - g["H"],
                       "S2": p - (g["H"] - g["L"])})
    m = lv.reindex(d["tday"].to_numpy())
    return {k: pd.Series(m[k].to_numpy(), index=d.index) for k in lv.columns}


# ---------- own panel ----------
@study("volume", "Volume", "Volume", params={"ma": 20}, hist=["Volume"], candle_colors=True,
       keywords="vol participation activity", about="Contracts traded each bar, colored by candle. Moves on "
       "rising volume are more trustworthy than moves on thin volume.")
def _volume(d, ma):
    return {"Volume": d["Volume"].astype(float), f"MA {ma}": sma(d["Volume"].astype(float), ma)}


@study("rsi", "Relative Strength Index (RSI)", "Momentum", params={"length": 14}, levels=[30, 70], range=(0, 100),
       keywords="overbought oversold momentum oscillator divergence", tracker="rsi",
       about="Momentum from 0 to 100. Above 70 = stretched up, below 30 = stretched down. In strong trends "
       "it can stay there for hours.")
def _rsi_study(d, length):
    return {f"RSI {length}": _rsi(d["Close"], length)}


@study("macd", "MACD", "Momentum", params={"fast": 12, "slow": 26, "signal": 9}, hist=["Histogram"], levels=[0],
       keywords="moving average convergence divergence momentum crossover", tracker="macd",
       about="The gap between a fast and slow EMA, a signal line, and a histogram of the difference. "
       "Histogram flipping sign = momentum changing hands.")
def _macd(d, fast, slow, signal):
    m = ema(d["Close"], fast) - ema(d["Close"], slow)
    s = ema(m, signal)
    return {"Histogram": m - s, "MACD": m, "Signal": s}


@study("stoch", "Stochastic", "Momentum", params={"length": 14, "smooth_k": 3, "smooth_d": 3}, levels=[20, 80],
       range=(0, 100), keywords="stochastic oscillator %k %d overbought oversold",
       about="Where the close sits inside the last N bars' range, 0 to 100. Above 80 = closing near the "
       "highs, below 20 = near the lows.")
def _stoch(d, length, smooth_k, smooth_d):
    hh, ll = highest(d["High"], length), lowest(d["Low"], length)
    k = sma(100 * (d["Close"] - ll) / (hh - ll).replace(0, np.nan), smooth_k)
    return {"%K": k, "%D": sma(k, smooth_d)}


@study("stoch_rsi", "Stochastic RSI", "Momentum", params={"rsi_length": 14, "length": 14, "smooth_k": 3, "smooth_d": 3},
       levels=[20, 80], range=(0, 100), keywords="stochrsi oscillator overbought oversold fast",
       about="The stochastic formula applied to RSI. Very fast; best for timing entries inside a trend "
       "you've already identified.")
def _stoch_rsi(d, rsi_length, length, smooth_k, smooth_d):
    r = _rsi(d["Close"], rsi_length)
    hh, ll = highest(r, length), lowest(r, length)
    k = sma(100 * (r - ll) / (hh - ll).replace(0, np.nan), smooth_k)
    return {"%K": k, "%D": sma(k, smooth_d)}


@study("cci", "Commodity Channel Index (CCI)", "Momentum", params={"length": 20}, levels=[-100, 100],
       keywords="cci oscillator lambert", about="How far the typical price is from its average, scaled by "
       "average deviation. Beyond ±100 = unusually strong move.")
def _cci(d, length):
    tp = (d["High"] + d["Low"] + d["Close"]) / 3
    ma = sma(tp, length)
    md = tp.rolling(length, min_periods=length).apply(lambda x: float(np.mean(np.abs(x - x.mean()))), raw=True)
    return {f"CCI {length}": (tp - ma) / (0.015 * md.replace(0, np.nan))}


@study("willr", "Williams %R", "Momentum", params={"length": 14}, levels=[-80, -20], range=(-100, 0),
       keywords="williams r oscillator overbought oversold", about="Like the stochastic, flipped: 0 = at "
       "the highs of the last N bars, -100 = at the lows.")
def _willr(d, length):
    hh, ll = highest(d["High"], length), lowest(d["Low"], length)
    return {"%R": -100 * (hh - d["Close"]) / (hh - ll).replace(0, np.nan)}


@study("roc", "Rate of change (ROC)", "Momentum", params={"length": 12}, levels=[0],
       keywords="momentum percent change roc", about="Percent change over the last N bars. Crossing zero = "
       "momentum flipping.")
def _roc(d, length):
    return {f"ROC {length}": 100 * (d["Close"] / d["Close"].shift(length) - 1)}


@study("atr", "Average True Range (ATR)", "Volatility", params={"length": 14}, tracker="atr14",
       keywords="volatility range stop sizing", about="The average bar size including gaps. Used to size "
       "stops and positions: a wider ATR means wider stops and fewer contracts.")
def _atr(d, length):
    return {f"ATR {length}": atr(d, length)}


@study("adx", "ADX / DMI", "Trend", params={"length": 14}, levels=[20, 25],
       keywords="adx dmi directional movement trend strength +di -di wilder",
       about="ADX measures trend strength (above 25 = trending, below 20 = ranging). +DI above -DI = "
       "buyers pressing, below = sellers.")
def _adx(d, length):
    up, dn = d["High"].diff(), -d["Low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    a = atr(d, length).replace(0, np.nan)
    pdi, mdi = 100 * rma(plus, length) / a, 100 * rma(minus, length) / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return {"ADX": rma(dx, length), "+DI": pdi, "-DI": mdi}


@study("obv", "On-balance volume (OBV)", "Volume", params={}, keywords="obv volume accumulation distribution",
       about="A running total that adds volume on up bars and subtracts it on down bars. OBV rising while "
       "price is flat hints at quiet buying.")
def _obv(d):
    return {"OBV": (np.sign(d["Close"].diff()).fillna(0) * d["Volume"]).cumsum()}


@study("mfi", "Money Flow Index (MFI)", "Volume", params={"length": 14}, levels=[20, 80], range=(0, 100),
       keywords="money flow volume rsi overbought oversold", about="RSI weighted by volume. Above 80 = heavy "
       "buying pressure, below 20 = heavy selling.")
def _mfi(d, length):
    tp = (d["High"] + d["Low"] + d["Close"]) / 3
    mf = tp * d["Volume"]
    pos = mf.where(tp.diff() > 0, 0.0).rolling(length, min_periods=length).sum()
    neg = mf.where(tp.diff() < 0, 0.0).rolling(length, min_periods=length).sum()
    return {f"MFI {length}": _ratio_index(pos, neg)}


@study("cmf", "Chaikin Money Flow (CMF)", "Volume", params={"length": 20}, levels=[0],
       keywords="chaikin money flow accumulation distribution", about="Whether closes land near the highs "
       "or lows of their bars, weighted by volume. Above 0 = accumulation, below = distribution.")
def _cmf(d, length):
    rng = (d["High"] - d["Low"]).replace(0, np.nan)
    mfv = ((d["Close"] - d["Low"]) - (d["High"] - d["Close"])) / rng * d["Volume"]
    vol = d["Volume"].rolling(length, min_periods=length).sum().replace(0, np.nan)
    return {f"CMF {length}": mfv.rolling(length, min_periods=length).sum() / vol}


# ---------- plugins ----------
def load_plugins(reload: bool = False) -> None:
    """Import every .py in analyst/plugins and the user's indicators folder. Bad files are reported, not fatal."""
    global _source
    if reload:
        for k in [k for k, v in REGISTRY.items() if v["source"] != "built-in"]:
            del REGISTRY[k]
    elif any(v["source"] != "built-in" for v in REGISTRY.values()) or LOAD_ERRORS:
        return
    LOAD_ERRORS.clear()
    for folder, label in ((BUILTIN_PLUGINS, "community"), (USER_PLUGINS, "yours")):
        if not folder.is_dir():
            continue
        for f in sorted(folder.glob("*.py")):
            if f.name.startswith("_"):
                continue
            _source = label
            try:
                spec = importlib.util.spec_from_file_location(f"fa_indicator_{label}_{f.stem}", f)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            except Exception as e:  # a broken plugin shouldn't take the app down
                LOAD_ERRORS.append(f"{f.name}: {e}")
            finally:
                _source = "built-in"


def catalog() -> List[Dict]:
    load_plugins()
    return [{k: v for k, v in s.items() if k != "fn"} for s in REGISTRY.values()]


def _clean_params(s: Dict, given: Optional[Dict]) -> Dict:
    out = {}
    for k, default in s["params"].items():
        v = (given or {}).get(k, default)
        try:
            if isinstance(default, bool):
                v = bool(v)
            elif isinstance(default, int):
                v = int(min(500, max(1, round(float(v)))))
            elif isinstance(default, float):
                v = float(min(1000.0, max(0.0001, float(v))))
        except (TypeError, ValueError):
            v = default
        out[k] = v
    return out


def _series(x, n: int) -> List[Optional[float]]:
    a = np.asarray(x, dtype=float)[-n:]
    return [None if not np.isfinite(v) else round(float(v), 6) for v in a]


def compute(d: pd.DataFrame, specs: List[Dict], last_n: int) -> List[Dict]:
    """Run each requested study on the bars; return the last `last_n` values of every output."""
    load_plugins()
    out = []
    for spec in specs or []:
        s = REGISTRY.get((spec or {}).get("id"))
        if not s:
            continue
        p = _clean_params(s, spec.get("params"))
        item = {k: s[k] for k in ("id", "name", "pane", "hist", "dots", "fill", "levels", "range", "autoscale",
                                  "candle_colors", "tracker")}
        item["params"] = p
        item["key"] = spec.get("key") or s["id"]
        try:
            res = s["fn"](d, **p)
            item["lines"] = [{"name": k, "values": _series(v, last_n)} for k, v in res.items()]
        except Exception as e:
            item["error"] = f"{e.__class__.__name__}: {e}"
            item["lines"] = []
        out.append(item)
    return out
