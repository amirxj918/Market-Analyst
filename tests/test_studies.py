"""The indicator library: every study runs, the math matches known values, plugins load safely."""
import math

import numpy as np
import pandas as pd

from analyst import patterns, studies


def frame(closes, volume=100.0):
    idx = pd.date_range("2026-11-02 18:00", periods=len(closes), freq="5min", tz="America/New_York")
    c = pd.Series(closes, index=idx, dtype=float)
    o = c.shift().fillna(c.iloc[0])
    df = pd.DataFrame({"Open": o, "High": np.maximum(o, c) + 0.5, "Low": np.minimum(o, c) - 0.5, "Close": c,
                       "Volume": volume})
    return patterns.prepare(df)


def wave(n=600):
    t = np.arange(n)
    return 100 + 5 * np.sin(t / 15) + t * 0.01


def test_every_study_runs_and_returns_the_requested_tail():
    d = frame(wave())
    specs = [{"id": s["id"]} for s in studies.catalog()]
    assert len(specs) >= 25
    out = studies.compute(d, specs, 100)
    assert len(out) == len(specs)
    for r in out:
        assert "error" not in r, (r["id"], r.get("error"))
        assert r["lines"], r["id"]
        for line in r["lines"]:
            assert len(line["values"]) == 100
        # every study has at least one real number at the end (warm-up is over by bar 600)
        assert any(line["values"][-1] is not None for line in r["lines"]), r["id"]


def test_known_values():
    d = frame([float(x) for x in range(1, 201)])
    get = lambda sid, **p: {l["name"]: l["values"][-1] for l in studies.compute(d, [{"id": sid, "params": p}], 1)[0]["lines"]}  # noqa: E731
    assert get("sma", length=10)["SMA 10"] == 195.5              # mean of 191..200
    assert get("rsi", length=14)["RSI 14"] > 99                  # only up closes
    assert get("roc", length=10)["ROC 10"] == round(100 * (200 / 190 - 1), 6)
    assert get("willr", length=14)["%R"] > -10                   # closing near the highs
    macd = get("macd")
    assert macd["MACD"] > 0 and math.isclose(macd["Histogram"], macd["MACD"] - macd["Signal"], abs_tol=1e-5)


def test_bad_params_are_clamped_not_crashing():
    d = frame(wave(300))
    r = studies.compute(d, [{"id": "ema", "params": {"length": "abc"}}, {"id": "ema", "params": {"length": 10 ** 9}},
                            {"id": "nope"}], 5)
    assert [x["params"]["length"] for x in r] == [20, 500]       # unknown id skipped, junk -> default, huge -> 500


def test_plugins_load_and_broken_ones_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(studies, "USER_PLUGINS", tmp_path)
    (tmp_path / "mine.py").write_text(
        "from analyst.studies import study, ema\n"
        "@study('test_ribbon', 'Test ribbon', 'Trend', pane='price', params={'fast': 3})\n"
        "def f(d, fast):\n    return {'Fast': ema(d['Close'], fast)}\n")
    (tmp_path / "broken.py").write_text("this is not python(\n")
    studies.load_plugins(reload=True)
    try:
        cat = {s["id"]: s for s in studies.catalog()}
        assert cat["test_ribbon"]["source"] == "yours"
        assert cat["squeeze"]["source"] == "community"
        assert any("broken.py" in e for e in studies.LOAD_ERRORS)
        r = studies.compute(frame(wave(100)), [{"id": "test_ribbon"}], 3)[0]
        assert r["lines"][0]["name"] == "Fast" and r["lines"][0]["values"][-1] is not None
    finally:
        monkeypatch.undo()
        studies.load_plugins(reload=True)
    assert "test_ribbon" not in studies.REGISTRY
