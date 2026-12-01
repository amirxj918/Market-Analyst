"""Command line: python -m analyst <command> ... (see README.md)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from typing import Dict, Optional

from . import collectors as col
from . import backtest, notify, setups, snapshot, store, synth, webhook
from .instruments import INSTRUMENTS, resolve
from .watcher import LEVEL_KEYS, Watcher

KIND_TITLES = {"context": "What's driving it", "bull_case": "Bull case", "bear_case": "Bear case",
               "risk": "Risks", "level": "Levels that matter"}


def _inst(symbol: str):
    """A built-in futures symbol (NQ, MES, GC...) or any Yahoo Finance ticker (AAPL, SPY, BTC-USD, EURUSD=X)."""
    return resolve(symbol)


def render(snap: Dict, ai: Optional[Dict]) -> str:
    f, sig = snap["facts"], snap["signal"]
    chg = f.get("change", {}).get("display", "n/a")
    lines = [f"{snap['symbol']} · {snap['name']} · {f['price']['display']} ({chg}) · "
             f"data as of {snap['data_as_of'][11:16]} ET ({snap['data_age_min']} min old, Yahoo delayed feed)", ""]
    lean = "MIXED" if sig.get("mixed") else sig["lean"].upper()
    lines.append(f"RULES   {lean}   score {sig['score']:+d} of {sig['max_score']}   agreement {sig['confidence']}")
    for c in sig["components"]:
        tag = "now " if c.get("group") == "now" else "sess"
        lines.append(f"  {tag} {c['vote']:+d}  {c['name']}: {c['why']}")
    if sig.get("mixed_note"):
        lines.append(f"  {sig['mixed_note']}")
    if sig.get("note"):
        lines.append(f"  note: {sig['note']}")
    if snap["flags"]:
        lines += ["", "FLAGS"] + [f"  {'!!' if fl['severity'] == 'high' else '! '} {fl['text']}" for fl in snap["flags"]]

    lvls = [f"{f[k]['label'].split(' (')[0]} {f[k]['display']}" for k in LEVEL_KEYS if k in f]
    lines += ["", "KEY LEVELS"] + [f"  {l}" for l in lvls]
    evs = [v for k, v in f.items() if k.startswith("evt")]
    lines += ["", "EVENTS (next 24h, medium/high impact)"] + ([f"  {e['display']}" for e in evs] or ["  none"])

    if ai is not None:
        lines.append("")
        if not ai.get("ok"):
            lines.append(f"AI BRIEF unavailable: {ai.get('error')}")
        else:
            b = ai["brief"]
            agree = "" if b["lean"] == sig["lean"] else f"   (disagrees with rules: {sig['lean']})"
            lines.append(f"AI BRIEF ({ai.get('model')})   {b['lean'].upper()} / {b['confidence']}{agree}")
            if b["headline"]:
                lines.append(f"  {b['headline']}")
            for kind, title in KIND_TITLES.items():
                items = [it for it in b["items"] if it["kind"] == kind]
                if items:
                    lines.append(f"  {title}:")
                    lines += [f"   • {it['text']}  [{', '.join(it['facts'])}]" for it in items]
            if ai["dropped"]:
                lines.append(f"  ({len(ai['dropped'])} statement(s) removed by the purity check - see --json)")
    lines += ["", "Analysis only, not trade instructions."]
    return "\n".join(lines)


def cmd_brief(a) -> None:
    inst = _inst(a.symbol)
    now = datetime.now(col.ET)
    snap = snapshot.build(inst, now)
    cfg = notify.config()
    ai = None if a.no_ai else synth.synthesize(snap, now, cfg["model"], cfg.get("anthropic_api_key"))
    store.log(snap, inst.data_ticker, ai)
    if a.json:
        print(json.dumps({"snapshot": snap, "ai": ai}, indent=1, default=str))
    else:
        print(render(snap, ai))


def cmd_watch(a) -> None:
    inst = _inst(a.symbol)
    cfg = notify.config()
    w = Watcher(inst, a.brief_every, not a.no_ai, cfg["model"], cfg.get("anthropic_api_key"))
    print(f"Watching {inst.symbol} every {a.interval}s; AI brief every {a.brief_every} min "
          f"({'off' if a.no_ai else cfg['model']}). Ctrl+C to stop.", flush=True)
    while True:
        now = datetime.now(col.ET)
        try:
            r = w.tick(now)
            snap = r["snap"]
            f, sig = snap["facts"], snap["signal"]
            if r["stale"]:
                print(f"[{now:%H:%M}] {inst.symbol} data {snap['data_age_min']} min old - market closed or "
                      f"feed delayed; alerts paused.", flush=True)
            else:
                print(f"[{now:%H:%M}] {inst.symbol} {f['price']['display']} {sig['lean']} "
                      f"{sig['score']:+d}/{sig['max_score']}", flush=True)
            for al in r["alerts"]:
                notify.send(al["title"], al["body"], al["priority"])
            if r["briefed"]:
                print(render(snap, r["ai"]), flush=True)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # keep the loop alive through flaky free data sources
            print(f"[{now:%H:%M}] error: {e}", flush=True)
        time.sleep(a.interval)


def cmd_score(a) -> None:
    if a.signals:
        r = store.score_signals()
        print(f"Logged setup signals: {r['total']}")
        if not r["by_symbol"]:
            print("None yet - run `signal` or `watch` during market hours.")
        for sym, v in r["by_symbol"].items():
            done = v["signals"] - v["open"]
            line = f"  {sym:5s} {v['signals']:3d} signals   target {v['target']}  stop {v['stop']}  other {v['other']}  open {v['open']}"
            if done:
                line += f"   target hit {v['hit_rate']:.0%}   avg {v['avg_r']:+.2f}R"
            print(line)
        return
    r = store.score(a.horizon)
    print(f"Scored {a.horizon} min after each brief. Logged {r['total_logged']}, still pending {r['pending']}.")
    if not r["by_source"]:
        print("No scorable directional calls yet - run briefs during market hours and check back.")
    for k, v in r["by_source"].items():
        print(f"  {k:12s} {v['calls']:4d} calls   hit rate {v['hit_rate']:.0%}")


def _side(v: int) -> str:
    return {1: "LONG", -1: "SHORT"}.get(v, "none")


def cmd_signal(a) -> None:
    inst = _inst(a.symbol)
    now = datetime.now(col.ET)
    df = col.bars(inst.data_ticker, "5d", "1m")
    if df.empty:
        sys.exit(f"No 1-minute data for {inst.symbol}")
    c = setups.current(inst, df, now=now)
    age = int((now - c["bar_time"]).total_seconds() // 60) - 1
    print(f"{inst.symbol} VWAP pullback · bar {c['bar_time']:%a %H:%M} ET ({age} min old, Yahoo delayed feed)")
    print(f"  price {c['price']:,.2f}   VWAP {c['vwap']:,.2f}   EMA9 {c['ema9']:,.2f} / EMA21 {c['ema21']:,.2f}")
    print(f"  1-minute ATR {c['atr']:.2f} pts -> minimum stop {c['min_stop_points']:g} pts "
          f"(${c['min_stop_points'] * inst.point_value:,.0f} per contract)")
    print(f"  bias: {_side(c['bias'])}" + ("" if c["bias"] else " (price isn't holding one side of VWAP with the EMAs agreeing)"))
    if c["trigger"] and c.get("plan"):
        pl = c["plan"]
        size = pl["contracts"]
        print(f"  TRIGGER {_side(pl['side'])}: entry ~{pl['entry']:,.2f}   stop {pl['stop']:,.2f} ({pl['stop_points']:g} pts, "
              f"from {pl['stop_from']})   target {pl['target']:,.2f}   size {size}")
        if age <= 30:
            store.log_signal(inst.symbol, inst.data_ticker, c["bar_time"], pl)
    elif c["trigger"]:
        print(f"  Trigger {_side(c['trigger'])}, but one contract at the needed stop risks more than "
              f"${setups.Params().risk_per_trade:,.0f}: skip.")
    else:
        print("  no trigger on the last bar")
    if c["today_triggers"]:
        print("  today's triggers: " + ", ".join(f"{t:%H:%M} {_side(v).lower()}" for t, v in c["today_triggers"][-8:]))
    print("\nAnalysis only, not trade instructions. Delayed data: confirm on your live chart before acting.")


def cmd_backtest(a) -> None:
    inst = _inst(a.symbol)
    df = col.history_1m(inst.data_ticker)
    p = setups.Params(target_r=a.target, stop_atr=a.stop_atr, ema_filter=not a.no_ema)
    r = backtest.run(inst, df, p, backtest.DayRules() if a.day_rules else None, backtest.Costs(commission=a.commission))
    s = r["summary"]
    print(f"{inst.symbol} VWAP pullback backtest · {r['first_bar']:%b %d} to {r['last_bar']:%b %d} "
          f"({r['sessions']} sessions of 1-minute bars)")
    print(f"  target {p.target_r}R · min stop {p.stop_atr}x ATR · EMA filter {'on' if p.ema_filter else 'off'} · "
          f"day rules {'on' if a.day_rules else 'off'} · ${a.commission:.2f}/contract commission · 1-tick slippage")
    if not s["trades"]:
        print("  No trades.")
        return
    pf = f"{s['profit_factor']:.2f}" if s["profit_factor"] is not None else "n/a"
    print(f"  trades {s['trades']}   win rate {s['win_rate']:.0%}   net ${s['net']:+,.2f}   profit factor {pf}")
    print(f"  avg win ${s['avg_win']:,.2f}   avg loss ${s['avg_loss']:,.2f}   expectancy ${s['expectancy']:+,.2f}/trade "
          f"({s['avg_r']:+.2f}R)")
    print(f"  max drawdown ${s['max_drawdown']:,.2f}   days traded {s['days_traded']} ({s['green_days']} green)   "
          f"best day ${s['best_day']:+,.2f}   worst day ${s['worst_day']:+,.2f}")
    print(f"  avg stop {s['avg_stop_points']:.1f} pts   avg hold {s['avg_minutes']:.0f} min   exits "
          + ", ".join(f"{k} {v}" for k, v in s["exits"].items()))
    if s["rule_stops"]:
        print("  day rules ended days: " + ", ".join(f"{k} {v}" for k, v in s["rule_stops"].items()))
    if s.get("breaks"):
        print(f"  breaks after losing streaks: {s['breaks']}")
    if a.trades:
        print()
        for t in r["trades"]:
            print(f"  {t['entry_time']:%m-%d %H:%M} {t['side']:5s} x{t['contracts']} @ {t['entry']:,.2f} "
                  f"stop {t['stop']:,.2f} tgt {t['target']:,.2f} -> {t['how']:9s} {t['exit']:,.2f} "
                  f"{t['bars']:3d}m  ${t['pnl']:+8.2f} ({t['r']:+.2f}R)")
    print("\nA backtest on a few weeks of delayed data is a first check, not proof. Watch `score --signals` live.")


def cmd_symbols(_a) -> None:
    for i in INSTRUMENTS.values():
        print(f"  {i.symbol:4s} {i.name:28s} {i.asset_class:7s} ${i.tick_value:,.2f}/tick")


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m analyst", description="Futures market analyst for CME contracts")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("brief", help="One-off analyst brief for a symbol")
    b.add_argument("symbol")
    b.add_argument("--no-ai", action="store_true", help="Rules and raw data only, no Claude call")
    b.add_argument("--json", action="store_true")
    b.set_defaults(fn=cmd_brief)

    w = sub.add_parser("watch", help="Monitor a symbol and push alerts")
    w.add_argument("symbol")
    w.add_argument("--interval", type=int, default=120, help="Seconds between checks (default 120)")
    w.add_argument("--brief-every", type=int, default=60, help="Minutes between AI briefs (default 60)")
    w.add_argument("--no-ai", action="store_true")
    w.set_defaults(fn=cmd_watch)

    s = sub.add_parser("score", help="Grade logged leans against what price did next")
    s.add_argument("--horizon", type=int, default=60, help="Minutes after each brief (default 60)")
    s.add_argument("--signals", action="store_true", help="Grade logged setup signals instead (stop or target first?)")
    s.set_defaults(fn=cmd_score)

    wh = sub.add_parser("webhook", help="Receive live setup alerts from TradingView (localhost)")
    wh.add_argument("--port", type=int, default=8788)
    wh.set_defaults(fn=lambda a: webhook.serve(a.port))

    sg = sub.add_parser("signal", help="Check the VWAP pullback setup on the latest 1-minute bar")
    sg.add_argument("symbol")
    sg.set_defaults(fn=cmd_signal)

    bt = sub.add_parser("backtest", help="Replay the VWAP pullback over saved 1-minute history")
    bt.add_argument("symbol")
    bt.add_argument("--target", type=float, default=1.5, help="Target in R (default 1.5)")
    bt.add_argument("--stop-atr", type=float, default=1.5, help="Minimum stop in 1-minute ATRs (default 1.5)")
    bt.add_argument("--no-ema", action="store_true", help="Drop the EMA9/EMA21 trend filter")
    bt.add_argument("--day-rules", action="store_true", help="Apply day rules: $200 daily loss, 12 trades, breaks after 3 losses in a row")
    bt.add_argument("--commission", type=float, default=1.50, help="Per contract round trip (default 1.50)")
    bt.add_argument("--trades", action="store_true", help="List every trade")
    bt.set_defaults(fn=cmd_backtest)

    sub.add_parser("symbols", help="List the built-in futures contracts (any Yahoo ticker also works)").set_defaults(fn=cmd_symbols)

    a = p.parse_args()
    try:
        a.fn(a)
    except KeyboardInterrupt:
        print("\nStopped.")
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
