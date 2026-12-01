"""TradingView webhook validation (no network, no notifications)."""
from datetime import datetime

import pytest

from analyst import webhook
from analyst.collectors import ET

SECRET = "s3cret"


def alert(**kw):
    base = {"secret": SECRET, "ticker": "MNQ1!", "time": 1793030400000, "side": 1,
            "entry": 29500.0, "stop": 29475.0, "target": 29537.5, "contracts": 2, "stop_points": 25}
    base.update(kw)
    return base


def run(payload):
    sent = []
    code, msg = webhook.handle(payload, SECRET, send=lambda t, b, p: sent.append((t, b)),
                               now=datetime(2026, 10, 26, 11, tzinfo=ET))
    return code, msg, sent


def test_accepts_logs_once_and_notifies():
    code, msg, sent = run(alert())
    assert (code, msg) == (200, "ok")
    assert "MNQ VWAP pullback LONG" in sent[0][0] and "29,475.00" in sent[0][1]
    assert run(alert())[:2] == (200, "duplicate")


@pytest.mark.parametrize("payload,code", [
    (alert(secret="nope"), 403),
    (alert(ticker="XYZ1!"), 400),
    (alert(side=0), 400),
    (alert(stop=29510.0), 400),            # stop above a long entry
    (alert(entry="abc"), 400),
])
def test_rejects_bad_alerts(payload, code):
    assert run(payload)[0] == code


def test_symbol_parsing():
    assert webhook._symbol("CME_MINI:MNQ1!") == "MNQ"
    assert webhook._symbol("MNQZ2026") == "MNQ"
    assert webhook._symbol("MES1!") == "MES"
