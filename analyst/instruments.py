"""Instruments: 30 built-in CME futures with exact contract specs, plus any Yahoo Finance ticker
(stocks, ETFs, indices, crypto, forex, other futures) built on the fly by `custom()`.
Micros share their parent's data feed."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    asset_class: str          # equity | metal | energy | crypto | fx (CME) | stock | future (any ticker)
    data_ticker: str          # Yahoo Finance ticker used for prices
    point_value: float        # $ per 1.0 price move, per contract
    tick_size: float
    micro: bool = False
    currencies: tuple = ("USD",)   # economic-calendar currencies that move it
    keywords: tuple = ()           # headline filter terms
    custom: bool = False           # True = built from a ticker search; tick size is inferred from price

    @property
    def tick_value(self) -> float:
        return self.point_value * self.tick_size


_EQ_KW = ("stock", "nasdaq", "s&p", "dow$", "equit", "fed", "powell", "rate", "inflation",
          "cpi", "jobs", "payroll", "earnings", "treasury", "yield", "tariff", "recession", "wall street")
_METAL_KW = ("gold", "silver", "copper", "platinum", "metal", "fed", "dollar", "inflation", "yield", "rate")
_ENERGY_KW = ("oil", "crude", "opec", "brent", "gas", "energy", "hormuz", "refiner", "inventor", "barrel")
_CRYPTO_KW = ("bitcoin", "crypto", "ether", "btc", "eth", "etf", "fed", "nasdaq")
_FX_KW = ("dollar", "fed", "ecb", "boj", "boe", "rba", "boc", "snb", "rbnz", "rate", "inflation",
          "currency", "forex", "yen", "euro", "sterling", "pound", "aussie", "loonie", "franc", "kiwi")


def _eq(sym, name, tkr, pv, tick, micro=False, extra_ccy=()):
    return Instrument(sym, name, "equity", tkr, pv, tick, micro, ("USD",) + extra_ccy, _EQ_KW)


def _fx(sym, name, tkr, pv, tick, ccy, kw, micro=False):
    return Instrument(sym, name, "fx", tkr, pv, tick, micro, ("USD", ccy), _FX_KW + kw)


_ALL: List[Instrument] = [
    # Equity indices
    _eq("ES", "E-mini S&P 500", "ES=F", 50, 0.25),
    _eq("MES", "Micro E-mini S&P 500", "ES=F", 5, 0.25, micro=True),
    _eq("NQ", "E-mini Nasdaq-100", "NQ=F", 20, 0.25),
    _eq("MNQ", "Micro E-mini Nasdaq-100", "NQ=F", 2, 0.25, micro=True),
    _eq("YM", "E-mini Dow", "YM=F", 5, 1.0),
    _eq("MYM", "Micro E-mini Dow", "YM=F", 0.5, 1.0, micro=True),
    _eq("RTY", "E-mini Russell 2000", "RTY=F", 50, 0.1),
    _eq("M2K", "Micro E-mini Russell 2000", "RTY=F", 5, 0.1, micro=True),
    _eq("NKD", "Nikkei 225 (USD)", "NKD=F", 5, 5.0, extra_ccy=("JPY",)),
    # Metals
    Instrument("GC", "Gold", "metal", "GC=F", 100, 0.1, keywords=_METAL_KW),
    Instrument("MGC", "Micro Gold", "metal", "GC=F", 10, 0.1, True, keywords=_METAL_KW),
    Instrument("SI", "Silver", "metal", "SI=F", 5000, 0.005, keywords=_METAL_KW),
    Instrument("HG", "Copper", "metal", "HG=F", 25000, 0.0005, keywords=_METAL_KW + ("china",)),
    Instrument("PL", "Platinum", "metal", "PL=F", 50, 0.1, keywords=_METAL_KW),
    # Energy
    Instrument("CL", "Crude Oil", "energy", "CL=F", 1000, 0.01, keywords=_ENERGY_KW),
    Instrument("MCL", "Micro Crude Oil", "energy", "CL=F", 100, 0.01, True, keywords=_ENERGY_KW),
    Instrument("NG", "Natural Gas", "energy", "NG=F", 10000, 0.001, keywords=_ENERGY_KW + ("weather", "lng")),
    # Crypto (micros)
    Instrument("MBT", "Micro Bitcoin", "crypto", "BTC=F", 0.1, 5.0, True, keywords=_CRYPTO_KW),
    Instrument("MET", "Micro Ether", "crypto", "ETH=F", 0.1, 0.5, True, keywords=_CRYPTO_KW),
    # FX
    _fx("6E", "Euro FX", "6E=F", 125000, 0.00005, "EUR", ("eur",)),
    _fx("M6E", "Micro Euro FX", "6E=F", 12500, 0.0001, "EUR", ("eur",), micro=True),
    _fx("E7", "E-mini Euro FX", "E7=F", 62500, 0.0001, "EUR", ("eur",)),
    _fx("6J", "Japanese Yen", "6J=F", 12500000, 0.0000005, "JPY", ("jpy",)),
    _fx("6B", "British Pound", "6B=F", 62500, 0.0001, "GBP", ("gbp",)),
    _fx("M6B", "Micro British Pound", "6B=F", 6250, 0.0001, "GBP", ("gbp",), micro=True),
    _fx("6A", "Australian Dollar", "6A=F", 100000, 0.00005, "AUD", ("aud",)),
    _fx("M6A", "Micro Australian Dollar", "6A=F", 10000, 0.0001, "AUD", ("aud",), micro=True),
    _fx("6C", "Canadian Dollar", "6C=F", 100000, 0.00005, "CAD", ("cad", "oil")),
    _fx("6S", "Swiss Franc", "6S=F", 125000, 0.00005, "CHF", ("chf",)),
    _fx("6N", "New Zealand Dollar", "6N=F", 100000, 0.00005, "NZD", ("nzd",)),
]

INSTRUMENTS: Dict[str, Instrument] = {i.symbol: i for i in _ALL}

# Cross-market context per asset class: (ticker, label, effect on the instrument when the
# context rises: +1 supportive, -1 headwind, threshold % change that counts as a real move)
CONTEXT: Dict[str, List[tuple]] = {
    "equity": [("^VIX", "VIX", -1, 5.0), ("^TNX", "US 10Y yield", -1, 1.5), ("DX-Y.NYB", "US Dollar Index", -1, 0.3)],
    "metal": [("DX-Y.NYB", "US Dollar Index", -1, 0.3), ("^TNX", "US 10Y yield", -1, 1.5)],
    "energy": [("DX-Y.NYB", "US Dollar Index", -1, 0.3), ("ES=F", "S&P 500 futures", +1, 0.5)],
    "crypto": [("NQ=F", "Nasdaq-100 futures", +1, 0.5), ("DX-Y.NYB", "US Dollar Index", -1, 0.3)],
    "fx": [("DX-Y.NYB", "US Dollar Index", -1, 0.3)],
    "stock": [("^VIX", "VIX", -1, 5.0), ("^TNX", "US 10Y yield", -1, 1.5), ("ES=F", "S&P 500 futures", +1, 0.5)],
    "future": [("DX-Y.NYB", "US Dollar Index", -1, 0.3), ("ES=F", "S&P 500 futures", +1, 0.5)],
}

# A peer index adds breadth confirmation for equity futures.
EQUITY_PEER = {"ES=F": ("NQ=F", "Nasdaq-100 futures"), "NQ=F": ("ES=F", "S&P 500 futures"),
               "YM=F": ("ES=F", "S&P 500 futures"), "RTY=F": ("ES=F", "S&P 500 futures"),
               "NKD=F": ("ES=F", "S&P 500 futures")}


# Headline relevance: "strong" words are about this market specifically and count double; the
# instrument's general keywords count once. Foreign-currency stories are dropped for non-FX markets
# unless they also hit a strong word.
NEWS_STRONG = {
    "equity": ("stock", "nasdaq", "s&p", "dow$", "wall street", "tech", "earnings", "chip", "russell",
               "nikkei", "index futures", "selloff", "rally"),
    "metal": ("gold", "silver", "copper", "platinum", "metal", "bullion"),
    "energy": ("oil", "crude", "opec", "brent", "natural gas", "lng", "refiner", "barrel", "hormuz", "gasoline"),
    "crypto": ("bitcoin", "crypto", "ether$", "btc", "eth$"),
    "stock": (),
    "future": (),
}
FX_STRONG = {"EUR": ("euro", "eur/", "ecb", "lagarde"), "JPY": ("yen", "jpy", "boj", "japan"),
             "GBP": ("pound", "sterling", "gbp", "boe", "bank of england"), "AUD": ("aussie", "aud", "rba", "australia"),
             "CAD": ("loonie", "cad", "boc", "canad"), "CHF": ("franc", "chf", "snb", "swiss"),
             "NZD": ("kiwi", "nzd", "rbnz", "new zealand")}
FOREIGN_FX = tuple(w for ws in FX_STRONG.values() for w in ws if w not in ("japan",))


def news_terms(inst: Instrument):
    """(strong, general, exclude) word lists for headline ranking."""
    if inst.asset_class == "fx":
        ccy = inst.currencies[-1]
        others = tuple(w for c, ws in FX_STRONG.items() if c != ccy for w in ws)
        return FX_STRONG.get(ccy, ()), ("dollar", "fed", "powell", "rate", "inflation", "cpi", "jobs"), others
    if inst.custom and inst.asset_class in ("stock", "future", "crypto"):
        # the ticker and company / product name are the strong words; the asset class supplies the rest
        general = {"stock": _EQ_KW, "future": ("futures", "dollar", "fed", "inflation", "rate"),
                   "crypto": _CRYPTO_KW}[inst.asset_class]
        return inst.keywords + NEWS_STRONG[inst.asset_class], general, FOREIGN_FX
    strong = NEWS_STRONG[inst.asset_class] + (("japan", "yen", "boj") if inst.symbol == "NKD" else ())
    exclude = tuple(w for w in FOREIGN_FX if inst.symbol != "NKD" or w not in ("yen", "boj"))
    return strong, inst.keywords, exclude


def get(symbol: str) -> Optional[Instrument]:
    return INSTRUMENTS.get(symbol.upper())


# ---------- any Yahoo ticker ----------
CLASS_FOR_TYPE = {"EQUITY": "stock", "ETF": "stock", "MUTUALFUND": "stock", "INDEX": "stock",
                  "FUTURE": "future", "CRYPTOCURRENCY": "crypto", "CURRENCY": "fx"}
SUPPORTED_TYPES = set(CLASS_FOR_TYPE)
_NAME_STOP = {"inc", "corp", "corporation", "company", "ltd", "plc", "the", "class", "group", "holdings", "trust",
              "etf", "fund", "index", "usd", "futures", "shares", "common", "stock", "ordinary", "limited",
              "year", "month", "mini", "micro"}


def guess_type(ticker: str) -> str:
    t = ticker.upper()
    if t.endswith("=F"):
        return "FUTURE"
    if t.endswith("=X"):
        return "CURRENCY"
    if t.startswith("^"):
        return "INDEX"
    if re.fullmatch(r"[A-Z0-9]{2,10}-(USD|USDT|EUR|BTC)", t):
        return "CRYPTOCURRENCY"
    return "EQUITY"


def custom(ticker: str, name: Optional[str] = None, quote_type: Optional[str] = None) -> Instrument:
    """An instrument for any Yahoo ticker. A built-in future's own Yahoo ticker (ES=F) maps to the built-in."""
    t = ticker.strip().upper()
    for i in _ALL:
        if i.data_ticker == t and not i.micro:
            return i
    qt = (quote_type or guess_type(t)).upper()
    cls = CLASS_FOR_TYPE.get(qt, "stock")
    nm = (name or t).strip()
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z&]{2,}", nm) if w.lower() not in _NAME_STOP][:2]
    base = re.sub(r"[=^].*|-.*", "", t).replace("^", "").lower()
    kws = tuple(dict.fromkeys(([base + "$"] if base else []) + words))
    ccys = ("USD",)
    if cls == "fx":
        pair = re.sub(r"=X$", "", t)
        other = [pair[i:i + 3] for i in (0, 3) if pair[i:i + 3] and pair[i:i + 3] != "USD"]
        ccys = ("USD", other[0]) if other else ("USD",)
    key = t if t not in INSTRUMENTS else t + "*"     # a stock that shares a futures symbol (e.g. ES) stays separate
    return Instrument(key, nm, cls, t, 1.0, 0.0, currencies=ccys, keywords=kws, custom=True)


def infer_tick(price: float, asset_class: str) -> float:
    """Price step for display when the contract spec is unknown: cents for stocks, ~5 significant digits otherwise."""
    if not price or price <= 0 or not math.isfinite(price):
        return 0.01
    if asset_class == "stock":
        return 0.01 if price >= 1 else 0.0001
    return min(0.01, max(1e-8, 10 ** (math.floor(math.log10(price)) - 4)))


def resolve(symbol: str, known: Optional[Dict[str, Dict]] = None) -> Instrument:
    """Built-in contract if it is one, otherwise a ticker instrument (named from the watch list or search)."""
    s = symbol.strip()
    if get(s) and not s.endswith("*"):
        return get(s)
    meta = (known or {}).get(s) or (known or {}).get(s.upper()) or {}
    return custom(s.rstrip("*"), meta.get("name"), meta.get("type"))


def context_for(inst: Instrument) -> List[tuple]:
    ctx = list(CONTEXT[inst.asset_class])
    if inst.asset_class == "equity" and inst.data_ticker in EQUITY_PEER:
        tkr, label = EQUITY_PEER[inst.data_ticker]
        ctx.append((tkr, label, +1, 0.5))
    return ctx
