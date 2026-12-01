"""Raw data collectors. Plain code only - no AI touches anything in this file.

Every collector returns data exactly as the source gave it (plus a fetch timestamp),
so later stages can always trace a number back to where it came from.
"""
from __future__ import annotations

import json
import re
import time
import warnings
from datetime import datetime, timedelta, timezone
from typing import Dict, List
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore", message=".*OpenSSL.*")

import feedparser  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import yfinance as yf  # noqa: E402

from . import paths  # noqa: E402

ET = ZoneInfo("America/New_York")
CACHE_DIR = paths.CACHE
UA = {"User-Agent": "Mozilla/5.0 (market-analyst)"}

CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
NEWS_FEEDS = {
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "CNBC Top News": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "CNBC Economy": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
    "FXStreet": "https://www.fxstreet.com/rss/news",
}


def _cached(name: str, max_age_s: int, fetch):
    """Small file cache so a 1-minute watch loop doesn't hammer free endpoints."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / name
    if path.exists() and time.time() - path.stat().st_mtime < max_age_s:
        return json.loads(path.read_text())
    data = fetch()
    path.write_text(json.dumps(data))
    return data


# ---------- prices ----------

def bars(ticker: str, period: str = "5d", interval: str = "5m") -> pd.DataFrame:
    """OHLCV bars indexed in US/Eastern. Yahoo futures data is delayed ~10-15 min."""
    df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
    if df.empty:
        return df
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).copy()   # Yahoo can end with an empty row
    df["Volume"] = df["Volume"].fillna(0)
    df.index = df.index.tz_convert(ET)
    return df


def history_1m(ticker: str, max_age_s: int = 120) -> pd.DataFrame:
    """Every 1-minute bar we can get, kept in a local file that grows each run.

    Yahoo serves 1-minute bars for the last ~30 days, at most 8 days per request, so older history
    only exists if an earlier run saved it.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{re.sub(r'[^A-Za-z0-9]', '_', ticker)}_1m.csv"
    old = pd.DataFrame()
    if path.exists():
        old = pd.read_csv(path, index_col=0)
        old.index = pd.to_datetime(old.index, utc=True).tz_convert(ET)
        if time.time() - path.stat().st_mtime < max_age_s:
            return old
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=29)
    if len(old):
        start = max(start, old.index[-1].astimezone(timezone.utc) - timedelta(hours=1))
    frames = [old]
    while start < end:
        chunk_end = min(start + timedelta(days=7), end)
        df = yf.Ticker(ticker).history(start=start, end=chunk_end, interval="1m", auto_adjust=False)
        if not df.empty:
            df = df[["Open", "High", "Low", "Close", "Volume"]]
            df.index = df.index.tz_convert(ET)
            frames.append(df)
        start = chunk_end
    out = pd.concat([f for f in frames if len(f)])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.to_csv(path)
    return out


# ---------- economic calendar ----------

def calendar() -> List[Dict]:
    """This week's events: title, country (currency), date (ET), impact, forecast, previous."""
    def fetch():
        r = requests.get(CALENDAR_URL, headers=UA, timeout=15)
        r.raise_for_status()
        return r.json()
    try:
        events = _cached("calendar.json", 3600, fetch)
    except Exception as e:  # calendar outages shouldn't kill the brief
        return [{"error": f"calendar unavailable: {e}"}]
    out = []
    for ev in events:
        try:
            when = datetime.fromisoformat(ev["date"]).astimezone(ET)
        except (KeyError, ValueError):
            continue
        out.append({**ev, "when": when})
    return out


def upcoming_events(currencies, now: datetime, hours: float = 24, impacts=("High", "Medium")) -> List[Dict]:
    evs = [e for e in calendar() if "when" in e]
    end = now + timedelta(hours=hours)
    return sorted(
        (e for e in evs if e["country"] in currencies and e["impact"] in impacts and now <= e["when"] <= end),
        key=lambda e: e["when"],
    )


def recent_events(currencies, now: datetime, hours: float = 12) -> List[Dict]:
    """Events that already printed today, with whatever actual/forecast fields the feed has."""
    evs = [e for e in calendar() if "when" in e]
    start = now - timedelta(hours=hours)
    return sorted(
        (e for e in evs if e["country"] in currencies and e["impact"] == "High" and start <= e["when"] < now),
        key=lambda e: e["when"],
    )


# ---------- headlines ----------

def headlines(strong, general, exclude=(), max_age_h: float = 18, limit: int = 8) -> List[Dict]:
    """Raw RSS headlines ranked by relevance. Titles are passed through verbatim.

    Score = 2 x market-specific words + 1 x general words. Kept if it has a market-specific word or at
    least two general ones; dropped if it's about a foreign currency and nothing market-specific.
    """
    def fetch():
        items = []
        for source, url in NEWS_FEEDS.items():
            feed = feedparser.parse(url, agent=UA["User-Agent"])
            for e in feed.entries[:40]:
                ts = e.get("published_parsed") or e.get("updated_parsed")
                if not ts:
                    continue
                items.append({
                    "source": source,
                    "title": e.get("title", "").strip(),
                    "link": e.get("link", ""),
                    "published": datetime(*ts[:6], tzinfo=timezone.utc).isoformat(),
                })
        return items
    try:
        items = _cached("news.json", 600, fetch)
    except Exception as e:
        return [{"error": f"news unavailable: {e}"}]

    def rx(words):
        # Match at word starts so "rate" hits "rates" but not "corporate"; a trailing "$" means whole word
        # only ("dow$" matches "Dow" but not "downside").
        pats = [re.escape(w[:-1]) + r"\b" if w.endswith("$") else re.escape(w) for w in words]
        return re.compile(r"\b(" + "|".join(pats) + ")", re.I) if words else None
    strong_rx, general_rx, excl_rx = rx(strong), rx(general), rx(exclude)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_h)
    seen, scored = set(), []
    for it in items:
        title = it["title"]
        if datetime.fromisoformat(it["published"]) < cutoff or title.lower() in seen:
            continue
        seen.add(title.lower())
        s_hits = len(set(m.lower() for m in strong_rx.findall(title))) if strong_rx else 0
        g_hits = len(set(m.lower() for m in general_rx.findall(title))) if general_rx else 0
        if excl_rx and excl_rx.search(title) and not s_hits:
            continue
        if s_hits or g_hits >= 2:
            scored.append((2 * s_hits + g_hits, it["published"], it))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [it for _, _, it in scored[:limit]]
