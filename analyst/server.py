"""Phone access: serves the app to your phone over home Wi-Fi while the Mac app is open.

The page itself holds no data. Every API call must carry the pairing token, which reaches the
phone only through the QR code shown in the Mac app (in the URL fragment, which browsers never
send to the server). Settings and the API key stay Mac-only.
"""
from __future__ import annotations

import hmac
import json
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from . import notify

PORT = 8787
HOST = "0.0.0.0"  # all interfaces, so phones on the same Wi-Fi can reach it
UI_DIR = Path(__file__).resolve().parent / "ui"
# Methods the phone may call. Settings, API key and notifications tests are deliberately absent.
REMOTE_ALLOWED = {"symbols", "ai_available", "brief", "watch_start", "watch_stop", "watch_state",
                  "studies", "study_data", "ticker_search", "watchlist", "watchlist_set", "quotes"}

SHIM = """<script>
(function () {
  var m = location.hash.match(/token=([A-Za-z0-9_-]+)/);
  var run = location.hash.match(/run=([A-Za-z0-9]+)/);
  window.FA_RUN = run ? run[1] : null;   // #run=NQ opens that contract and runs a brief
  var view = location.hash.match(/view=([A-Za-z0-9]+)/);
  window.FA_VIEW = view ? view[1] : null; // #view=3d opens the chart zoomed out
  try {
    if (m) { localStorage.setItem("fa_token", m[1]); history.replaceState(null, "", location.pathname); }
  } catch (e) {}
  var token = ""; try { token = localStorage.getItem("fa_token") || ""; } catch (e) {}
  window.FA_REMOTE = true;
  function call(name) {
    return function () {
      var args = Array.prototype.slice.call(arguments);
      return fetch("/api/" + name, { method: "POST", headers: { "Content-Type": "application/json", "X-FA-Token": token },
        body: JSON.stringify({ args: args }) }).then(function (r) {
          if (r.status === 401) { window.FA_UNPAIRED && window.FA_UNPAIRED(); return { error: "Not paired" }; }
          return r.json();
        }).catch(function () { return { error: "Can't reach your Mac. Is the app open and are you on the same Wi-Fi?" }; });
    };
  }
  window.pywebview = { api: new Proxy({}, { get: function (_, name) { return call(name); } }) };
  document.addEventListener("DOMContentLoaded", function () { window.dispatchEvent(new Event("pywebviewready")); });
})();
</script>"""

HEAD_EXTRA = """<link rel="manifest" href="/manifest.json">
<link rel="apple-touch-icon" href="/icon.png">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="Market Analyst">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="theme-color" content="#111110">"""

MANIFEST = {"name": "Market Analyst", "short_name": "Markets", "start_url": "/", "display": "standalone",
            "background_color": "#111110", "theme_color": "#111110",
            "icons": [{"src": "/icon.png", "sizes": "1024x1024", "type": "image/png"}]}


def finite(o):
    """JSON has no NaN or infinity: turn them into null so one bad number can't break the page."""
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    return o


def lan_ip() -> str:
    """This Mac's address on the local network (no packets are actually sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def token() -> str:
    cfg = notify.config()
    if not cfg.get("phone_token"):
        cfg = notify.save_config({"phone_token": secrets.token_urlsafe(24)})
    return cfg["phone_token"]


def reset_token() -> str:
    return notify.save_config({"phone_token": secrets.token_urlsafe(24)})["phone_token"]


def pair_url() -> str:
    return f"http://{lan_ip()}:{PORT}/#token={token()}"


def qr_svg(data: str) -> str:
    import qrcode
    import qrcode.image.svg
    img = qrcode.make(data, image_factory=qrcode.image.svg.SvgPathImage, border=2)
    return img.to_string(encoding="unicode")


def _make_handler(api):
    class Handler(BaseHTTPRequestHandler):
        server_version = "FuturesAnalyst"

        def log_message(self, *args):  # keep the app log quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                html = (UI_DIR / "index.html").read_text()
                html = html.replace("</head>", HEAD_EXTRA + "\n" + SHIM + "\n</head>", 1)
                self._send(200, html.encode(), "text/html; charset=utf-8")
            elif path == "/icon.png":
                self._send(200, (UI_DIR / "icon.png").read_bytes(), "image/png")
            elif path == "/manifest.json":
                self._send(200, json.dumps(MANIFEST).encode(), "application/manifest+json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if not self.path.startswith("/api/"):
                return self._send(404, b"not found", "text/plain")
            given = self.headers.get("X-FA-Token", "")
            if not given or not hmac.compare_digest(given, token()):
                return self._send(401, b'{"error":"Not paired"}', "application/json")
            name = self.path[len("/api/"):]
            if name not in REMOTE_ALLOWED:
                return self._send(403, b'{"error":"Not available from the phone"}', "application/json")
            try:
                length = min(int(self.headers.get("Content-Length") or 0), 100_000)
                args = json.loads(self.rfile.read(length) or b"{}").get("args", [])
                if not isinstance(args, list):
                    raise ValueError("args must be a list")
                result = getattr(api, name)(*args)
            except Exception as e:
                result = {"error": str(e)}
            self._send(200, json.dumps(finite(json.loads(json.dumps(result, default=str)))).encode(), "application/json")

    return Handler


class PhoneServer:
    def __init__(self, api):
        self.api = api
        self.httpd: Optional[ThreadingHTTPServer] = None

    @property
    def running(self) -> bool:
        return self.httpd is not None

    def start(self) -> Optional[str]:
        """Returns an error message, or None on success."""
        if self.httpd:
            return None
        try:
            self.httpd = ThreadingHTTPServer((HOST, PORT), _make_handler(self.api))
        except OSError as e:
            return f"Couldn't open port {PORT}: {e}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return None

    def stop(self) -> None:
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
