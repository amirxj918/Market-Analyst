"""Any-ticker support: instruments built from a search, the saved watch list, and JSON safety."""
import json
import math

from analyst import server
from analyst.instruments import custom, get, infer_tick, news_terms, resolve


def test_custom_tickers_get_the_right_class_and_news_words():
    aapl = custom("AAPL", "Apple Inc.", "EQUITY")
    assert (aapl.asset_class, aapl.custom, aapl.tick_size) == ("stock", True, 0.0)
    assert news_terms(aapl)[0][:2] == ("aapl$", "apple")
    assert custom("BTC-USD").asset_class == "crypto"                  # type guessed from the symbol
    eur = custom("EURUSD=X", "EUR/USD")
    assert eur.asset_class == "fx" and eur.currencies == ("USD", "EUR")
    assert custom("ZN=F").asset_class == "future" and custom("^GSPC").asset_class == "stock"


def test_built_in_futures_win_and_name_clashes_stay_separate():
    assert custom("NQ=F") is get("NQ")                               # Yahoo's NQ=F is the built-in contract
    assert resolve("NQ") is get("NQ")
    eversource = custom("ES", "Eversource Energy", "EQUITY")          # the stock ES is not the E-mini
    assert eversource.symbol == "ES*" and eversource.data_ticker == "ES"
    assert resolve("ES*", {"ES*": {"name": "Eversource Energy", "type": "EQUITY"}}).asset_class == "stock"


def test_tick_inferred_from_price():
    assert infer_tick(230.5, "stock") == 0.01
    assert infer_tick(0.42, "stock") == 0.0001
    assert infer_tick(1.0893, "fx") == 0.0001
    assert infer_tick(152.3, "fx") == 0.01
    assert infer_tick(95000, "crypto") == 0.01
    assert infer_tick(float("nan"), "crypto") == 0.01


def test_watchlist_is_validated_before_saving():
    from analyst import gui
    api = gui.Api.__new__(gui.Api)
    api._seen, api._quotes = {}, {}
    saved = api.watchlist_set([{"symbol": "NQ"}, {"symbol": "AAPL", "name": "Apple Inc.", "type": "equity"},
                               {"symbol": "NQ"}, {"symbol": "bad symbol; rm -rf"}, {"symbol": "X" * 30},
                               {"symbol": "TSLA", "type": "SPACESHIP"}])
    assert [w["symbol"] for w in saved] == ["NQ", "AAPL", "TSLA"]   # dupes, junk and over-long symbols dropped
    assert saved[0]["builtin"] and saved[1]["type"] == "EQUITY" and saved[2]["type"] is None
    assert api._resolve("AAPL").name == "Apple Inc."


def test_nan_never_reaches_the_page():
    out = server.finite({"a": float("nan"), "b": [1.5, float("inf")], "c": {"d": -float("inf"), "e": "x"}})
    assert out == {"a": None, "b": [1.5, None], "c": {"d": None, "e": "x"}}
    json.dumps(out, allow_nan=False)                                  # strict JSON, no NaN tokens
    assert not math.isnan(server.finite(2.0))
