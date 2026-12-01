"""Watch logic shared by the command line and the app window."""
from __future__ import annotations

import time
from datetime import datetime
from typing import Dict, List, Optional

from . import collectors as col
from . import setups, snapshot, store, synth
from .instruments import Instrument

LEVEL_KEYS = ("vwap", "prior_high", "prior_low", "overnight_high", "overnight_low", "or_high", "or_low")


class Watcher:
    def __init__(self, inst: Instrument, brief_every_min: int = 60, use_ai: bool = True,
                 model: str = synth.DEFAULT_MODEL, api_key: Optional[str] = None):
        self.inst = inst
        self.brief_every = brief_every_min * 60
        self.use_ai = use_ai
        self.model = model
        self.api_key = api_key
        self.prev_price: Optional[float] = None
        self.prev_lean: Optional[str] = None
        self.last_brief = 0.0
        self.sent = set()

    def _once(self, key: str) -> bool:
        if key in self.sent:
            return False
        self.sent.add(key)
        return True

    def tick(self, now: Optional[datetime] = None) -> Dict:
        """One check. Returns the snapshot plus any alerts that are new since the last check."""
        now = now or datetime.now(col.ET)
        day = now.date().isoformat()
        alerts: List[Dict] = []

        snap = snapshot.build(self.inst, now)
        f, sig, sym = snap["facts"], snap["signal"], self.inst.symbol
        p = f["price"]["value"]
        stale = snap["data_age_min"] > 30
        ai, briefed = None, False
        if not stale:
            if self.prev_lean and sig["lean"] != self.prev_lean:
                alerts.append({"title": f"{sym} lean flipped: {sig['lean']}",
                               "body": f"Rules now {sig['score']:+d} of {sig['max_score']} ({sig['confidence']}) "
                                       f"at {f['price']['display']}.", "priority": "high"})
            if self.prev_price is not None:
                for k in LEVEL_KEYS:
                    if k in f and (self.prev_price - f[k]["value"]) * (p - f[k]["value"]) < 0:
                        way = "above" if p > f[k]["value"] else "below"
                        alerts.append({"title": f"{sym} crossed {way} {f[k]['label'].split(' (')[0]}",
                                       "body": f"{f['price']['display']} vs level {f[k]['display']}",
                                       "priority": "default"})
            for fl in snap["flags"]:
                if fl["type"] in ("event", "volume") and fl["severity"] in ("high", "medium"):
                    name = fl["text"].split(" in ")[0]
                    key = (f"evt-high:{name}:{day}" if fl["type"] == "event" and fl["severity"] == "high"
                           else f"{fl['type']}:{name}:{now:%Y-%m-%d %H}")
                    if self._once(key):
                        alerts.append({"title": f"{sym} heads-up", "body": fl["text"], "priority": fl["severity"]})
            self.prev_price, self.prev_lean = p, sig["lean"]
            alerts += self._setup(now)

            if time.time() - self.last_brief >= self.brief_every:
                self.last_brief = time.time()
                briefed = True
                if self.use_ai:
                    ai = synth.synthesize(snap, now, self.model, self.api_key)
                store.log(snap, self.inst.data_ticker, ai)
                if ai and ai.get("ok") and ai["brief"]["headline"]:
                    alerts.append({"title": f"{sym} brief: {ai['brief']['lean']} ({ai['brief']['confidence']})",
                                   "body": ai["brief"]["headline"], "priority": "default"})
        return {"snap": snap, "stale": stale, "alerts": alerts, "ai": ai, "briefed": briefed}

    def _setup(self, now: datetime) -> List[Dict]:
        """Alert once when the VWAP pullback triggers on a fresh 1-minute bar."""
        try:
            c = setups.current(self.inst, col.bars(self.inst.data_ticker, "5d", "1m"), now=now)
        except Exception:
            return []
        pl = c.get("plan")
        if not pl or (now - c["bar_time"]).total_seconds() > 30 * 60:
            return []
        if not store.log_signal(self.inst.symbol, self.inst.data_ticker, c["bar_time"], pl):
            return []
        side = "LONG" if pl["side"] > 0 else "SHORT"
        return [{"title": f"{self.inst.symbol} VWAP pullback {side}",
                 "body": f"Bar {c['bar_time']:%H:%M} ET (delayed): entry ~{pl['entry']:,.2f}, stop {pl['stop']:,.2f} "
                         f"({pl['stop_points']:g} pts), target {pl['target']:,.2f}, {pl['contracts']} contract(s) at "
                         f"$100 risk. Confirm on your live chart.", "priority": "high"}]
