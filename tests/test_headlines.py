"""Headline relevance ranking (feeds are stubbed - no network)."""
from datetime import datetime, timezone

from analyst import collectors, instruments


def stub(monkeypatch, titles):
    now = datetime.now(timezone.utc).isoformat()
    items = [{"source": "Test", "title": t, "link": "https://example.com", "published": now} for t in titles]
    monkeypatch.setattr(collectors, "_cached", lambda name, age, fetch: items)


def titles_for(symbol):
    return [h["title"] for h in collectors.headlines(*instruments.news_terms(instruments.get(symbol)))]


def test_index_futures_skip_foreign_currency_stories(monkeypatch):
    stub(monkeypatch, ["Swiss Franc weakens as inflation rate rises", "Nasdaq rallies as chip stocks jump",
                       "Fed signals rate pause amid cooling inflation"])
    got = titles_for("NQ")
    assert got[0] == "Nasdaq rallies as chip stocks jump"
    assert "Swiss Franc weakens as inflation rate rises" not in got
    assert "Fed signals rate pause amid cooling inflation" in got   # two general hits still count


def test_fx_futures_keep_their_own_currency_only(monkeypatch):
    stub(monkeypatch, ["Euro slips after ECB speech", "Yen jumps on BoJ hike bets"])
    assert titles_for("6E") == ["Euro slips after ECB speech"]


def test_word_starts_only(monkeypatch):
    stub(monkeypatch, ["Corporate bonds and accelerated buybacks"])
    assert titles_for("ES") == []


def test_whole_word_terms(monkeypatch):
    stub(monkeypatch, ["Rupiah reforms and hedging against downside", "Dow jumps 400 points as stocks rally"])
    assert titles_for("YM") == ["Dow jumps 400 points as stocks rally"]
