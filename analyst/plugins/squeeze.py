"""Community indicator example: the volatility squeeze.

Copy this file as a starting point for your own. See analyst/studies.py for the full recipe.
"""
from analyst.studies import atr, ema, highest, lowest, sma, study


@study("squeeze", "Squeeze momentum", "Volatility", params={"length": 20, "bb_mult": 2.0, "kc_mult": 1.5},
       hist=["Momentum"], dots=["Squeeze on"], levels=[0],
       keywords="ttm squeeze bollinger keltner compression breakout momentum",
       about="Dots mark a squeeze: Bollinger Bands inside the Keltner Channel, a quiet market that often "
       "comes before a big move. The histogram shows which way momentum is leaning when it fires.")
def squeeze(d, length, bb_mult, kc_mult):
    c = d["Close"]
    sd = c.rolling(length, min_periods=length).std(ddof=0)
    basis, a = sma(c, length), atr(d, length)
    on = (basis + bb_mult * sd < ema(c, length) + kc_mult * a) & (basis - bb_mult * sd > ema(c, length) - kc_mult * a)
    mid = ((highest(d["High"], length) + lowest(d["Low"], length)) / 2 + basis) / 2
    return {"Momentum": ema(c - mid, 5), "Squeeze on": (on * 0.0).where(on)}
