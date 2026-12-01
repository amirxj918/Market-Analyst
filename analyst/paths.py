"""Where your data lives: settings, prediction log and cache.

Defaults to ~/Library/Application Support/Market Analyst so the Mac app, the Terminal menu and
the phone view all share one copy (and macOS never has to grant Desktop access).
Set FA_HOME to use a different folder.
"""
from __future__ import annotations

import os
from pathlib import Path

_SUPPORT = Path.home() / "Library" / "Application Support"
_DEFAULT, _OLD = _SUPPORT / "Market Analyst", _SUPPORT / "Futures Analyst"   # the app's old name
if not os.environ.get("FA_HOME") and _OLD.is_dir() and not _DEFAULT.exists():
    try:
        _OLD.rename(_DEFAULT)          # keep settings, API key, history and phone pairing after the rename
    except OSError:
        _DEFAULT = _OLD
HOME = Path(os.environ.get("FA_HOME") or _DEFAULT)
HOME.mkdir(parents=True, exist_ok=True)

CONFIG = HOME / "config.json"
DB = HOME / "predictions.db"
CACHE = HOME / "cache"
