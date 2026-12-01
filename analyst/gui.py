"""Desktop window for the analyst (pywebview + a local HTML page). Run: python -m analyst.gui"""
from __future__ import annotations

import json
import os
import re
import time
import sys
import threading
import webbrowser
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402
import webview  # noqa: E402

from . import collectors as col  # noqa: E402
from . import notify, server, snapshot, store, studies, synth, trackers  # noqa: E402
from .instruments import INSTRUMENTS, SUPPORTED_TYPES, custom, get, infer_tick, resolve  # noqa: E402
from .watcher import Watcher  # noqa: E402

UI = Path(__file__).resolve().parent / "ui" / "index.html"
CLASS_NAMES = {"equity": "Equity indices", "metal": "Metals", "energy": "Energy", "crypto": "Crypto", "fx": "Currencies"}
# A starter watch list showing the range: index futures, gold, oil, an ETF, a stock, crypto and forex.
DEFAULT_WATCHLIST = [{"symbol": s} for s in ("NQ", "ES", "GC", "CL")] + [
    {"symbol": "SPY", "name": "SPDR S&P 500 ETF Trust", "type": "ETF"},
    {"symbol": "AAPL", "name": "Apple Inc.", "type": "EQUITY"},
    {"symbol": "BTC-USD", "name": "Bitcoin USD", "type": "CRYPTOCURRENCY"},
    {"symbol": "EURUSD=X", "name": "EUR/USD", "type": "CURRENCY"}]
_SYMBOL_OK = re.compile(r"^[A-Za-z0-9.^=\-*]{1,24}$")


def _plain(obj):
    """Make results JSON-safe for the page: datetimes become strings, NaN/inf become null (JSON has no NaN)."""
    return server.finite(json.loads(json.dumps(obj, default=str)))


def _err(e: Exception) -> Dict:
    return {"error": str(e) or e.__class__.__name__}


class Api:
    def __init__(self):
        self._window: Optional[webview.Window] = None
        self._watch_thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.watching: Optional[str] = None
        self._last_tick: Optional[Dict] = None
        self._phone = server.PhoneServer(self)
        self._seen: Dict[str, Dict] = {}          # tickers met in searches this session: symbol -> name/type
        self._quotes: Dict[str, tuple] = {}       # data ticker -> (fetched_at, quote)

    # ----- market -----
    def symbols(self):
        groups: Dict[str, list] = {}
        for i in INSTRUMENTS.values():
            groups.setdefault(CLASS_NAMES[i.asset_class], []).append(
                {"symbol": i.symbol, "name": i.name, "tick_value": i.tick_value})
        return groups

    def _key(self) -> Optional[str]:
        return notify.config().get("anthropic_api_key") or None

    def brief(self, symbol: str, use_ai: bool, quiet: bool = False):
        """quiet=True is the once-a-minute auto refresh: fresh data, no AI call, nothing logged."""
        try:
            inst = self._resolve(symbol)
            now = datetime.now(col.ET)
            snap = snapshot.build(inst, now)
            cfg = notify.config()
            ai = synth.synthesize(snap, now, cfg["model"], self._key()) if use_ai and not quiet else None
            if not quiet:
                store.log(snap, inst.data_ticker, ai)
            return _plain({"snap": snap, "ai": ai})
        except Exception as e:
            return _err(e)

    # ----- tickers: search and watch list -----
    def _known(self) -> Dict[str, Dict]:
        return {**self._seen, **{w["symbol"]: w for w in self._watch_raw()}}

    def _resolve(self, symbol: str):
        return resolve(symbol, self._known())

    def _watch_raw(self) -> list:
        wl = notify.config().get("watchlist")
        return wl if isinstance(wl, list) else DEFAULT_WATCHLIST

    def watchlist(self):
        out = []
        for w in self._watch_raw():
            i = self._resolve(w["symbol"])
            out.append({"symbol": i.symbol, "name": i.name, "type": w.get("type") or ("FUTURE" if not i.custom else None),
                        "builtin": not i.custom})
        return out

    def watchlist_set(self, items: list):
        clean, seen = [], set()
        for w in (items or [])[:40]:
            sym = str((w or {}).get("symbol") or "").strip()
            if not _SYMBOL_OK.match(sym) or sym in seen:
                continue
            seen.add(sym)
            entry = {"symbol": sym}
            if not get(sym) or sym.endswith("*"):
                typ = str(w.get("type") or "").upper()
                entry.update(name=str(w.get("name") or sym)[:80], type=typ if typ in SUPPORTED_TYPES else None)
            clean.append(entry)
        notify.save_config({"watchlist": clean})
        return self.watchlist()

    def ticker_search(self, query: str):
        """Built-in futures first, then Yahoo Finance's symbol search (stocks, ETFs, indices, crypto, forex, futures)."""
        q = str(query or "").strip()[:40]
        if not q:
            return {"results": []}
        ql = q.lower()
        results = [{"symbol": i.symbol, "name": i.name, "type": "FUTURE", "exchange": "CME (built-in)", "builtin": True}
                   for i in INSTRUMENTS.values() if i.symbol.lower().startswith(ql) or ql in i.name.lower()][:6]
        err = None
        try:
            import yfinance as yf
            for qt in yf.Search(q, max_results=12, news_count=0).quotes:
                typ = (qt.get("quoteType") or "").upper()
                if typ not in SUPPORTED_TYPES or not qt.get("symbol"):
                    continue
                name = qt.get("shortname") or qt.get("longname") or qt["symbol"]
                inst = custom(qt["symbol"], name, typ)
                if any(r["symbol"] == inst.symbol for r in results):
                    continue
                self._seen[inst.symbol] = {"symbol": inst.symbol, "name": inst.name, "type": typ}
                results.append({"symbol": inst.symbol, "name": inst.name, "type": typ,
                                "exchange": qt.get("exchDisp") or qt.get("exchange") or "", "builtin": not inst.custom})
        except Exception as e:
            err = f"Ticker search is unavailable right now ({e.__class__.__name__}). Built-in contracts still work."
        return {"results": results[:16], "error": err}

    def quotes(self, symbols: list):
        """Last price and change vs the prior session close for the watch list (one batched download)."""
        import yfinance as yf
        insts = {s: self._resolve(s) for s in (symbols or [])[:40] if isinstance(s, str) and _SYMBOL_OK.match(s)}
        now = time.time()
        need = sorted({i.data_ticker for i in insts.values()
                       if now - self._quotes.get(i.data_ticker, (0, None))[0] > 45})
        if need:
            try:
                df = yf.download(need, period="5d", interval="5m", group_by="ticker", progress=False,
                                 auto_adjust=False, threads=True)
                for t in need:
                    try:
                        sub = (df[t] if len(need) > 1 else df.droplevel(1, axis=1) if df.columns.nlevels > 1 else df).dropna(subset=["Close"])
                        if sub.empty:
                            continue
                        idx = sub.index.tz_convert(col.ET) if sub.index.tz is not None else sub.index.tz_localize("UTC").tz_convert(col.ET)
                        tday = pd.Series((idx + timedelta(hours=6)).date, index=sub.index)
                        last = float(sub["Close"].iloc[-1])
                        prev = sub["Close"][tday < tday.iloc[-1]]
                        pc = float(prev.iloc[-1]) if len(prev) else None
                        today = sub["Close"][(tday == tday.iloc[-1]).to_numpy()]
                        step = max(1, len(today) // 40)    # ~40 points is plenty for a sparkline
                        spark = [float(x) for x in today.iloc[::step]] + ([last] if (len(today) - 1) % step else [])
                        self._quotes[t] = (now, {"last": last, "change_pct": (last / pc - 1) * 100 if pc else None,
                                                 "as_of": idx[-1].strftime("%H:%M"), "spark": spark, "prev": pc})
                    except Exception:
                        continue
            except Exception:
                pass
        out = {}
        for s, i in insts.items():
            q = self._quotes.get(i.data_ticker, (0, None))[1]
            if q:
                dp = snapshot._decimals(i.tick_size if i.tick_size > 0 else infer_tick(q["last"], i.asset_class))
                out[s] = {**q, "display": f"{q['last']:,.{min(dp, 6)}f}"}
        return out

    # ----- indicators -----
    def studies(self, reload: bool = False):
        """The indicator search list: chart studies plus reading-only cards from trackers.py."""
        if reload:
            studies.load_plugins(reload=True)
        linked = {s["tracker"] for s in studies.catalog() if s["tracker"]}
        readings = [{"id": "r:" + t["id"], "name": t["name"], "category": t["category"], "about": t["what"],
                     "keywords": t.get("basics", ""), "kind": "reading", "tracker": t["id"], "default": t["default"],
                     "source": "built-in", "params": {}}
                    for t in trackers.CATALOG if t["id"] not in linked]
        return _plain({"items": [{**s, "kind": "chart"} for s in studies.catalog()] + readings,
                       "errors": studies.LOAD_ERRORS})

    def study_data(self, symbol: str, specs: list):
        frame = snapshot.last_frame(symbol)
        if not frame:
            return {"error": "Sync first"}
        d5, n = frame
        return _plain({"t": [int(t.timestamp() * 1000) for t in d5.index[-n:]],
                       "studies": studies.compute(d5, specs, n)})

    def open_indicator_folder(self):
        """Mac only: show your personal indicators folder in Finder (made on first use, with a template)."""
        studies.USER_PLUGINS.mkdir(parents=True, exist_ok=True)
        tpl = studies.USER_PLUGINS / "example_indicator.py.txt"
        if not tpl.exists():
            tpl.write_text((studies.BUILTIN_PLUGINS / "squeeze.py").read_text()
                           .replace('"squeeze"', '"my_squeeze"').replace('"Squeeze momentum"', '"My squeeze"')
                           + "\n# Rename this file to end in .py, edit it, then press Reload in the indicator search.\n")
        import subprocess
        subprocess.run(["open", str(studies.USER_PLUGINS)], check=False)
        return {"ok": True, "path": str(studies.USER_PLUGINS)}

    def watch_start(self, symbol: str, use_ai: bool):
        self.watch_stop()
        cfg = notify.config()
        w = Watcher(self._resolve(symbol), int(cfg.get("brief_every_min") or 60), use_ai, cfg["model"], self._key())
        self._stop = threading.Event()
        self.watching = symbol
        stop = self._stop

        def loop():
            while not stop.is_set():
                try:
                    r = w.tick()
                    for al in r["alerts"]:
                        notify.send(al["title"], al["body"], al["priority"])
                    payload = {"symbol": symbol, "snap": r["snap"], "stale": r["stale"], "alerts": r["alerts"],
                               "ai": r["ai"], "at": datetime.now(col.ET).strftime("%H:%M:%S")}
                except Exception as e:
                    payload = {"symbol": symbol, "error": str(e), "at": datetime.now(col.ET).strftime("%H:%M:%S")}
                if stop.is_set():
                    break
                self._last_tick = _plain(payload)
                if self._window:
                    self._window.evaluate_js(f"window.onWatchTick({json.dumps(self._last_tick)})")
                stop.wait(120)

        self._watch_thread = threading.Thread(target=loop, daemon=True)
        self._watch_thread.start()
        return {"watching": symbol}

    def watch_stop(self):
        self._stop.set()
        self.watching = None
        self._last_tick = None
        return {"watching": None}

    def ai_available(self):
        return {"available": bool(self._key() or os.environ.get("ANTHROPIC_API_KEY"))}

    def watch_state(self):
        """Lets the phone (and a reloaded window) catch up with the watcher running on the Mac."""
        return {"watching": self.watching, "last": self._last_tick}

    # ----- phone access -----
    def phone_info(self):
        cfg = notify.config()
        info = {"enabled": bool(cfg.get("phone_access")), "running": self._phone.running}
        if self._phone.running:
            url = server.pair_url()
            info.update(url=url.split("#")[0], qr_svg=server.qr_svg(url))
        return info

    def phone_enable(self, on: bool):
        notify.save_config({"phone_access": bool(on)})
        if on:
            err = self._phone.start()
            if err:
                return {**self.phone_info(), "error": err}
        else:
            self._phone.stop()
        return self.phone_info()

    def phone_reset(self):
        server.reset_token()
        return self.phone_info()

    # ----- settings -----
    def settings_get(self):
        cfg = notify.config()
        key_source = "saved" if cfg.get("anthropic_api_key") else "environment" if os.environ.get(
            "ANTHROPIC_API_KEY") else None
        return {"model": cfg["model"], "brief_every_min": cfg.get("brief_every_min", 60),
                "mac_notifications": cfg["mac_notifications"], "ntfy_topic": cfg.get("ntfy_topic") or "",
                "key_source": key_source}

    def settings_save(self, values: Dict):
        updates = {"model": values.get("model") or synth.DEFAULT_MODEL,
                   "brief_every_min": max(5, int(values.get("brief_every_min") or 60)),
                   "mac_notifications": bool(values.get("mac_notifications")),
                   "ntfy_topic": (values.get("ntfy_topic") or "").strip() or None}
        key = (values.get("api_key") or "").strip()
        if key:
            updates["anthropic_api_key"] = key
        if values.get("clear_key"):
            updates["anthropic_api_key"] = None
        notify.save_config(updates)
        return self.settings_get()

    def open_link(self, url: str):
        """Headlines open in your normal browser, never inside the app window."""
        if isinstance(url, str) and url.startswith(("https://", "http://")):
            webbrowser.open(url)
        return {"ok": True}

    def test_notification(self):
        notify.send("Market Analyst", "Test alert - notifications are working.")
        return {"ok": True}


def _mac_identity():
    """Show "Market Analyst" and its icon in the Dock and menu bar instead of "Python"."""
    try:
        from AppKit import NSApplication, NSImage
        from Foundation import NSBundle
        info = NSBundle.mainBundle().infoDictionary()
        info["CFBundleName"] = "Market Analyst"
        icon = NSImage.alloc().initWithContentsOfFile_(str(UI.parent / "icon.png"))
        if icon:
            NSApplication.sharedApplication().setApplicationIconImage_(icon)
    except Exception:
        pass


def main():
    if sys.platform == "darwin":
        _mac_identity()
    api = Api()
    window = webview.create_window("Market Analyst", url=str(UI), js_api=api,
                                   width=1320, height=880, min_size=(980, 640))
    api._window = window
    if notify.config().get("phone_access"):
        api._phone.start()
    window.events.closing += lambda: (api.watch_stop(), None)[1]   # handlers must return None
    webview.start(debug=bool(os.environ.get("FA_DEBUG")))


if __name__ == "__main__":
    main()
