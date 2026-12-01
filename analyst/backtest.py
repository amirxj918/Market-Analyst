"""Replays the VWAP pullback over 1-minute history, optionally with day rules (a daily loss
limit, a trade cap, breaks after losing streaks, profit stops).

Fills are deliberately pessimistic:
- entry at the next bar's open plus 1 tick of slippage;
- stops fill 1 tick worse;
- a bar that touches both the stop and the target counts as a stop;
- commission per contract per round trip (default $1.50 for a micro).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from .instruments import Instrument
from .setups import Params, levels, prepare


@dataclass(frozen=True)
class DayRules:
    daily_loss: float = 200.0      # stop for the day at this loss
    loss_streak: int = 3           # losses in a row before a break
    break_min: int = 15
    max_trades: int = 12
    soft_lock: float = 600.0       # half size from here
    hard_lock: float = 1000.0      # done for the day
    giveback_after: float = 400.0  # stop if half of a peak this size is given back
    cooldown_min: int = 5          # wait after a stop-out before the next entry


@dataclass(frozen=True)
class Costs:
    slippage_ticks: int = 1
    commission: float = 1.50       # per contract, round trip


def resolve(d: pd.DataFrame, start: int, side: int, entry: float, stop: float, target: float,
            inst: Instrument, p: Params = Params(), costs: Costs = Costs()) -> Dict:
    """Walk forward from bar `start` until the stop, the target or the flat time. Pure function."""
    slip = costs.slippage_ticks * inst.tick_size
    tday = d["tday"].iloc[start]
    for j in range(start, len(d)):
        ts, bar = d.index[j], d.iloc[j]
        if bar["tday"] != tday:
            # Session ended without the flat check firing (data gap): exit at the last close seen.
            prev = d.iloc[j - 1]
            return {"exit": float(prev["Close"]), "exit_time": d.index[j - 1], "how": "session end", "bars": j - start}
        hit_stop = bar["Low"] <= stop if side > 0 else bar["High"] >= stop
        hit_target = bar["High"] >= target if side > 0 else bar["Low"] <= target
        if hit_stop:
            return {"exit": stop - side * slip, "exit_time": ts, "how": "stop", "bars": j - start + 1}
        if hit_target:
            return {"exit": target, "exit_time": ts, "how": "target", "bars": j - start + 1}
        if ts.time() >= p.flat:
            return {"exit": float(bar["Close"]), "exit_time": ts, "how": "flat time", "bars": j - start + 1}
    last = d.iloc[-1]
    return {"exit": float(last["Close"]), "exit_time": d.index[-1], "how": "open", "bars": len(d) - start}


def run(inst: Instrument, df: pd.DataFrame, p: Params = Params(), rules: Optional[DayRules] = None,
        costs: Costs = Costs()) -> Dict:
    d = prepare(df, p)
    trig = d["trigger"].to_numpy()
    tdays = d["tday"].to_numpy()
    slip = costs.slippage_ticks * inst.tick_size
    trades: List[Dict] = []
    days: Dict = {}
    i, n = 0, len(d)
    next_ok = d.index[0]
    while i < n - 1:
        side = int(trig[i])
        if not side or d.index[i] < next_ok or tdays[i + 1] != tdays[i]:
            i += 1
            continue
        tday = tdays[i]
        day = days.setdefault(tday, {"pnl": 0.0, "peak": 0.0, "losses": 0, "streak": 0, "breaks": 0,
                                     "trades": 0, "stopped": None})
        if day["stopped"]:
            i += 1
            continue
        bar = d.iloc[i]
        entry = float(d["Open"].iloc[i + 1]) + side * slip
        swing = float(bar["swing_low"] if side > 0 else bar["swing_high"])
        plan = levels(inst, side, entry, swing, float(bar["atr"]), p)
        if plan is None:
            i += 1
            continue
        contracts = plan["contracts"]
        if rules and day["pnl"] >= rules.soft_lock:
            contracts //= 2
            if contracts < 1:
                i += 1
                continue
        out = resolve(d, i + 1, side, entry, plan["stop"], plan["target"], inst, p, costs)
        pnl = (out["exit"] - entry) * side * inst.point_value * contracts - costs.commission * contracts
        r_mult = (out["exit"] - entry) * side / plan["stop_points"]
        trades.append({"tday": tday, "entry_time": d.index[i + 1], "side": "long" if side > 0 else "short",
                       "entry": entry, "stop": plan["stop"], "target": plan["target"],
                       "stop_points": plan["stop_points"], "stop_from": plan["stop_from"], "contracts": contracts,
                       **out, "pnl": pnl, "r": r_mult})
        day["pnl"] += pnl
        day["peak"] = max(day["peak"], day["pnl"])
        day["trades"] += 1
        wait = 0
        if pnl < 0:
            day["losses"] += 1
            day["streak"] += 1
            wait = rules.cooldown_min if rules else 0
            if rules and day["streak"] >= rules.loss_streak:
                wait, day["streak"] = max(wait, rules.break_min), 0
                day["breaks"] += 1
        else:
            day["streak"] = 0
        exit_pos = d.index.get_loc(out["exit_time"])
        next_ok = out["exit_time"] + pd.Timedelta(minutes=wait + 1)
        if rules:
            if day["pnl"] <= -rules.daily_loss:
                day["stopped"] = "daily loss"
            elif day["trades"] >= rules.max_trades:
                day["stopped"] = "max trades"
            elif day["pnl"] >= rules.hard_lock:
                day["stopped"] = "profit stop"
            elif day["peak"] >= rules.giveback_after and day["pnl"] <= day["peak"] / 2:
                day["stopped"] = "giveback"
        i = max(i + 1, exit_pos + 1)
    return {"trades": trades, "days": days, "summary": summarize(trades, days),
            "first_bar": d.index[0], "last_bar": d.index[-1],
            "sessions": int(d["tday"].nunique())}


def summarize(trades: List[Dict], days: Dict) -> Dict:
    if not trades:
        return {"trades": 0}
    pnl = [t["pnl"] for t in trades]
    wins = [x for x in pnl if x > 0]
    losses = [x for x in pnl if x <= 0]
    eq = peak = mdd = 0.0
    for x in pnl:
        eq += x
        peak = max(peak, eq)
        mdd = max(mdd, peak - eq)
    day_pnl = [v["pnl"] for v in days.values() if v["trades"]]
    stops: Dict[str, int] = {}
    for v in days.values():
        if v["stopped"]:
            stops[v["stopped"]] = stops.get(v["stopped"], 0) + 1
    exits: Dict[str, int] = {}
    for t in trades:
        exits[t["how"]] = exits.get(t["how"], 0) + 1
    return {"trades": len(trades), "net": sum(pnl), "win_rate": len(wins) / len(trades),
            "avg_win": sum(wins) / len(wins) if wins else 0.0,
            "avg_loss": sum(losses) / len(losses) if losses else 0.0,
            "profit_factor": (sum(wins) / -sum(losses)) if losses and sum(losses) < 0 else None,
            "expectancy": sum(pnl) / len(trades), "avg_r": sum(t["r"] for t in trades) / len(trades),
            "max_drawdown": mdd, "days_traded": len(day_pnl), "green_days": sum(1 for x in day_pnl if x > 0),
            "best_day": max(day_pnl), "worst_day": min(day_pnl), "rule_stops": stops, "exits": exits,
            "breaks": sum(v.get("breaks", 0) for v in days.values()),
            "avg_stop_points": sum(t["stop_points"] for t in trades) / len(trades),
            "avg_minutes": sum(t["bars"] for t in trades) / len(trades)}

