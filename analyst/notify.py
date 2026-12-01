"""Alerts: terminal always, macOS notification center, and optionally your phone via ntfy."""
from __future__ import annotations

import json
import subprocess
import sys
from typing import Dict

import requests

from . import paths

CONFIG = paths.CONFIG
DEFAULTS = {"model": "claude-opus-5-5", "mac_notifications": True, "ntfy_topic": None,
            "ntfy_server": "https://ntfy.sh", "anthropic_api_key": None, "brief_every_min": 60}


def save_config(updates: Dict) -> Dict:
    cfg = config()
    cfg.update(updates)
    CONFIG.write_text(json.dumps(cfg, indent=1))
    CONFIG.chmod(0o600)  # may hold an API key: readable by you only
    return cfg


def config() -> Dict:
    cfg = dict(DEFAULTS)
    if CONFIG.exists():
        cfg.update(json.loads(CONFIG.read_text()))
    return cfg


def send(title: str, body: str, priority: str = "default") -> None:
    cfg = config()
    print(f"\n🔔 {title}\n   {body}", flush=True)
    if cfg["mac_notifications"] and sys.platform == "darwin":
        # Pass text as arguments (not spliced into the script) so quotes can't break it.
        subprocess.run(["osascript", "-e", "on run argv", "-e",
                        "display notification (item 2 of argv) with title (item 1 of argv)",
                        "-e", "end run", title, body[:240]], check=False, capture_output=True)
    if cfg["ntfy_topic"]:
        try:
            requests.post(f"{cfg['ntfy_server'].rstrip('/')}/{cfg['ntfy_topic']}", data=body.encode(),
                          headers={"Title": title.encode("ascii", "ignore").decode(),
                                   "Priority": "high" if priority == "high" else "default"},
                          timeout=10)
        except requests.RequestException as e:
            print(f"   (ntfy push failed: {e})", flush=True)
