"""Receives live setup alerts from TradingView (tradingview/vwap_pullback.pine) as webhooks.

Listens on localhost only; TradingView reaches it through a tunnel you run in front of it (README).
Every alert must carry the shared secret saved in config.json, or it is refused. Accepted alerts
are logged for `score --signals` and sent to your Mac and phone.
"""
from __future__ import annotations

import hmac
import json
import math
import re
import secrets
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, Optional, Tuple

from . import collectors as col
from . import notify, store
from .instruments import get

PORT = 8788
MAX_BODY = 4096


def ensure_secret() -> str:
    cfg = notify.config()
    if not cfg.get("webhook_secret"):
        cfg = notify.save_config({"webhook_secret": secrets.token_urlsafe(18)})
    return cfg["webhook_secret"]


def _symbol(ticker: str) -> str:
    """'CME_MINI:MNQ1!' or 'MNQZ2026' -> 'MNQ'."""
    t = ticker.split(":")[-1].upper()
    t = re.sub(r"\d+!$", "", t)
    return re.sub(r"[FGHJKMNQUVXZ]\d{2,4}$", "", t)


def handle(payload: Dict, secret: str, send: Callable[[str, str, str], None] = notify.send,
           now: Optional[datetime] = None) -> Tuple[int, str]:
    """Validate one alert, then log and announce it. Returns (HTTP status, message)."""
    if not secret or not hmac.compare_digest(str(payload.get("secret", "")), secret):
        return 403, "bad secret"
    inst = get(_symbol(str(payload.get("ticker", ""))))
    if not inst:
        return 400, f"unknown symbol {payload.get('ticker')!r}"
    try:
        side = int(payload["side"])
        entry, stop, target = (float(payload[k]) for k in ("entry", "stop", "target"))
        bar_time = datetime.fromtimestamp(int(payload["time"]) / 1000, col.ET)
        contracts = int(payload.get("contracts", 0))
    except (KeyError, TypeError, ValueError):
        return 400, "missing or malformed fields"
    if side not in (1, -1) or not all(math.isfinite(x) for x in (entry, stop, target)):
        return 400, "bad side or prices"
    if (entry - stop) * side <= 0 or (target - entry) * side <= 0:
        return 400, "stop and target must sit on opposite sides of the entry"
    stop_points = abs(entry - stop)
    plan = {"side": side, "entry": entry, "stop": stop, "target": target}
    if not store.log_signal(inst.symbol, inst.data_ticker, bar_time, plan):
        return 200, "duplicate"

    now = now or datetime.now(col.ET)
    size_note = f"{contracts} contract(s) at the indicator's risk setting"
    word = "LONG" if side > 0 else "SHORT"
    send(f"{inst.symbol} VWAP pullback {word} (live)",
         f"Bar {bar_time:%H:%M} ET: entry ~{entry:,.2f}, stop {stop:,.2f} ({stop_points:g} pts), "
         f"target {target:,.2f}, {size_note}. Check the chart before acting.", "high")
    return 200, "ok"


def _handler(secret: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self, code: int, text: str) -> None:
            body = text.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._reply(200, "ok") if self.path == "/health" else self._reply(404, "not found")

        def do_POST(self):
            if self.path.split("?")[0] != "/tv":
                return self._reply(404, "not found")
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                return self._reply(413, "body too large or empty")
            try:
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError
            except ValueError:
                return self._reply(400, "not JSON")
            code, msg = handle(payload, secret)
            print(f"[{datetime.now(col.ET):%H:%M:%S}] {code} {msg} {payload.get('ticker', '')}", flush=True)
            self._reply(code, msg)
    return Handler


def serve(port: int = PORT) -> None:
    secret = ensure_secret()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), _handler(secret))
    print(f"Listening for TradingView alerts on http://127.0.0.1:{port}/tv (localhost only).")
    print(f"Webhook secret: {secret}")
    print("  Paste it into the indicator's 'Webhook secret' input, and point the alert's webhook URL at")
    print("  your tunnel address + /tv. Ctrl+C to stop.", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
