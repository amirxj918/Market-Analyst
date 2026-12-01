# Market Analyst

**An AI market analyst that has to show its work, and a test harness that checks whether any of it
actually predicts anything.**

A macOS desktop app (with a phone view over home Wi-Fi) for intraday traders. Open one of 30 built-in
CME futures (ES, NQ, gold, crude oil, currency futures and more), or search any ticker Yahoo Finance
carries (stocks, ETFs, indices, crypto, forex, other futures) and keep your own watch list. For
whatever you open, it answers three questions:

1. **What is price doing right now?** Two reads: the session (since the 6 p.m. ET open for futures,
   the 9:30 open for stocks), and the last 1–3 hours. When they disagree it says *Mixed* instead of
   picking a side.
2. **Where does it usually go from here?** The typical move left before the close, and the odds of
   reaching each level, built from past sessions at the same time of day.
3. **Has any of this worked before?** Every pattern and every lean is replayed on that market's own
   history and compared with chance.

Claude writes a plain-English brief on top. Every sentence must cite the numbers it uses, and any
sentence quoting a number that isn't in the data is deleted before you see it.

> Analysis and education only. It never places trades, and nothing it shows is financial advice.

| Mac app | Phone view |
|---|---|
| ![Mac app](docs/screenshots/desktop.png) | ![Phone view](docs/screenshots/phone.png) |

<details>
<summary>The whole screen: chart, indicator readings, then every card packed into balanced columns</summary>

![Full screen](docs/screenshots/overview.png)
</details>

*Real (delayed) market data from Nov 30, 2026, with the AI brief off so nothing shown is staged.*

## Why I built this as a finance major

I'm a finance student at Rutgers Business School (Class of 2027), not a computer science major. I paper
trade futures, and I kept running into the same thing: trading tools, social media "strategies" and AI
chatbots that sound certain but never show their evidence. My investments and statistics coursework
taught me to ask two questions about any claim: compared with what, and how sure are we?

So I built the tool I wanted, one that treats every signal as a claim to be tested. That's the same
discipline finance asks for everywhere else: check the numbers, compare against a baseline, and don't
trust a result until the sample is big enough. Building it with an AI coding assistant meant my job was
the part a finance person should own: deciding what to measure, how to test it, and what counts as
evidence. It also showed me firsthand where AI helps in finance and where it needs guardrails.

## What I found

The most useful result is a negative one. On 74 sessions of 5-minute bars (Aug 17 – Nov 27, 2026),
with each signal tested as "does price move 1 ATR its way before 1 ATR against within an hour?":

- **No price-action pattern cleared the bar** on NQ, ES, gold or crude oil. That covers fair value
  gaps, liquidity sweeps, break of structure, change of character, engulfing, pin bar and
  displacement candles.
- **An early "edge" faded as the sample grew.** Fair value gaps forming on NQ won 56% vs 49% by
  chance at 50 sessions, which looked real. At 74 sessions it was 54% and no longer significant.
  That is why a pattern needs 30+ cases and a 99% confidence interval above chance to earn an Edge
  badge.
- **Agreement isn't conviction.** On NQ, when the session read and the last-hours read agreed, the
  next hour went the other way more often: 41% vs 49%, worse than chance at 99% confidence.
- **The forward view describes distance, not direction.** The odds of touching a level say how far
  price usually travels from this time of day, which helps with targets and stops. They don't say
  which way.

The app shows these track records on screen, next to each signal, so a trader sees the evidence
instead of a confident-looking label.

## How it works

The hard problem with an AI market analyst is trust. A language model will happily invent a price
target, so the AI only ever explains numbers that plain code computed.

```mermaid
flowchart LR
  A[Collectors<br/>prices · calendar · headlines] --> B[Indicators, patterns, history<br/>pure code]
  B --> C[Fact sheet<br/>every number has an id]
  C --> D[Claude writes the brief<br/>must cite fact ids]
  D --> E{Fact-check}
  E -- every number found in cited facts --> F[Shown to you]
  E -- invented or uncited --> G[Dropped and counted]
```

| Stage | Module | What it does |
|---|---|---|
| Collect | `collectors.py` | Yahoo Finance bars, ForexFactory calendar, RSS headlines ranked by market relevance. No AI. |
| Compute | `indicators.py` | One shared pass over the bars: CME trading day, session VWAP, ATR, EMAs, session levels. |
| | `momentum.py` | The "right now" read: last-hour move, EMA 9/21, swing highs and lows, position in the 3-hour range. |
| | `patterns.py` | Fair value gaps, liquidity sweeps, structure breaks and candle patterns, detected bar by bar. |
| | `edge.py` | Replays every signal over saved history; Wilson confidence intervals against a same-hours baseline. |
| | `outlook.py` | Day type, typical move to the close, level-touch odds, watch list. |
| | `studies.py` | The chart indicator library and plugin loader; `plugins/` holds community indicators. |
| Assemble | `snapshot.py` | Builds the fact sheet and the two-clock rules lean. |
| Explain | `synth.py` | Claude (structured outputs) writes the brief; `check()` deletes any sentence whose numbers aren't in the facts it cites. |
| Score | `store.py` | Logs every lean and grades it against what price did 30, 60 and 120 minutes later. |
| Show | `gui.py`, `server.py`, `ui/index.html` | Native window (pywebview) plus a token-protected phone view on the local network. |

## Features

- **Ticker search and watch list.** Search by symbol or name ("Tesla", "SPY", "bitcoin", "EUR/USD");
  results come from Yahoo Finance, with the built-in futures listed first. Star tickers into your
  watch list: it's the market picker at the top, and a widget of cards under it shows each
  ticker's price, change and today's path as a sparkline against the prior close. Built-in futures use exact contract specs; for any other ticker the analyst infers
  price precision from the price and picks context markets and news keywords by asset class (stocks
  are checked against VIX, yields and S&P futures; crypto against Nasdaq and the dollar).
- **An interactive chart.** 5-minute candles over the last three sessions with session VWAP, key
  levels, fair value gaps, equal highs/lows and sweep/structure markers, drawn on a canvas. Drag to
  pan, pinch or ⌘-scroll to zoom, or jump to 1H / 4H / Session / 3D. Hovering (or tapping on a
  phone) shows the bar's open, high, low and close, the VWAP, and the top and bottom of every open
  fair value gap. One crosshair runs through the price chart and every indicator panel.
- **Indicator search with 25+ standard studies**: moving averages (SMA, EMA, WMA, Hull), VWAP
  bands, Bollinger, Keltner and Donchian channels, Supertrend, Parabolic SAR, Ichimoku, pivot
  points, volume, RSI, MACD, Stochastic, Stoch RSI, CCI, Williams %R, ROC, ATR, ADX/DMI, OBV, MFI and
  Chaikin Money Flow. Every setting is editable, and you can add the same study twice (EMA 9 and
  EMA 21). The readings card under the chart uses the same list, so whatever you add shows up in
  both places with its latest value and a plain-English read.
- **Anyone can add indicators.** An indicator is one decorated Python function returning pandas
  Series (see the recipe at the top of [`analyst/studies.py`](analyst/studies.py) and the example in
  [`analyst/plugins/squeeze.py`](analyst/plugins/squeeze.py)). Drop it in `analyst/plugins/` to
  share it through a pull request, or in your own indicators folder for just your Mac. Broken files
  are reported in the search panel instead of crashing the app.
- **Refreshes itself.** The screen pulls fresh data every minute (every 5 minutes while the market
  is closed) and keeps your zoom and open sections. **Sync** forces a refresh now and, if "AI brief"
  is ticked, asks Claude for a new write-up, so you only pay for AI calls you ask for.
- **No dead space.** Below the chart, each card drops into whichever column is shortest (three
  columns on wide screens, two on laptops, one ordered list on a phone), so columns end level.
- **The rest of the screen**: the right-now read and its four checks, day type with the typical move
  to 4 p.m., one table of every level with its distance and touch odds, recent patterns with their
  hit rate vs chance, ranked headlines, Claude's brief, and how the lean is scored.
- **VWAP pullback setup** coded as fixed rules on 1-minute bars, with a backtest that uses
  pessimistic fills and optional day rules (daily loss limit, trade cap, breaks after losing
  streaks).
- **Alerts** check every 2 minutes and notify your Mac and phone when the lean flips, price crosses
  a key level, or a high-impact release is near.
- **Phone view**: pair once by QR code. The pairing key travels in the URL fragment, so it's never
  sent to the server or logged, and your API key never leaves the Mac. `#run=NQ` (or `#run=AAPL`)
  opens a market directly and `#view=3d` sets the chart zoom, which works as a home-screen shortcut.
  The watch list is saved on the Mac, so the phone sees the same one.
- **TradingView webhook** (`tradingview/vwap_pullback.pine`) for live signals, since the free data
  feed is delayed.

## Run it

Requires macOS with Python 3.9+ and, for AI briefs, an
[Anthropic API key](https://console.anthropic.com).

```bash
git clone <this repo> && cd Market-Analyst
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m analyst.gui          # the app window
./build_app.sh                           # or build a double-clickable "Market Analyst.app"
```

Add your API key in the app under ⚙︎ → App. It's stored in
`~/Library/Application Support/Market Analyst/config.json`, readable only by your user.
`ANTHROPIC_API_KEY` in your environment also works. Without a key, everything except the AI brief
still works.

### Command line

```bash
.venv/bin/python -m analyst brief NQ --no-ai                       # rules and data only
.venv/bin/python -m analyst brief AAPL --no-ai                     # any Yahoo ticker: SPY, BTC-USD, EURUSD=X
.venv/bin/python -m analyst brief NQ                               # with Claude's brief
.venv/bin/python -m analyst watch MES                              # alerts every 2 min
.venv/bin/python -m analyst signal MNQ                             # VWAP pullback on the last bar
.venv/bin/python -m analyst backtest MNQ --trades                  # replay saved 1-minute history (--day-rules)
.venv/bin/python -m analyst score --horizon 60                     # grade logged leans
.venv/bin/python -m analyst webhook                                # TradingView alerts, localhost only
```

To use the webhook, add the indicator in TradingView's Pine Editor and put the secret the command
prints into its **Webhook secret** input. Expose port 8788 with a tunnel such as
`cloudflared tunnel --url http://localhost:8788`, then create an alert on **Any alert() function
call** pointing at `<tunnel address>/tv`. Webhooks need a paid TradingView plan.

### Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

50 tests, no network, using a temporary data folder:

- the fact-check (invented numbers, missing or unknown citations, allowed rounding);
- the two-clock lean, including a selloff inside an up day reading as Mixed;
- pattern detection (gap formation and retest, sweeps, structure breaks) and the race and
  confidence-interval math;
- every chart indicator against known values, bad settings, and plugin loading (including a broken
  plugin file);
- any-ticker instruments (asset class, news words, name clashes like the stock ES vs the E-mini),
  watch-list validation, and keeping NaN out of the page;
- headline ranking, the VWAP pullback setup and backtest, and the webhook.

## Limits

- **Prices are delayed 10–15 minutes** (Yahoo Finance's free feed). Fine for context, not for
  timing entries.
- **Stocks are regular hours only** (9:30–4:00 ET bars), so there's no pre-market range. Searched
  tickers don't have exact contract specs, so dollar-per-point math (backtest, webhook sizing) is
  per share or per unit.
- **Small samples.** Yahoo serves only 60 days of 5-minute bars, so the app saves every download and
  the history grows with use. Re-check the track records as it does.
- **The AI brief hasn't been graded yet.** The scorer has logged 234 rules-only briefs; Claude's leans
  start being graded once an API key is in use.
- **Cost:** each AI brief is one Claude call, a few cents.

## How it was built

I designed this project and built it with an AI coding assistant (Claude Code). That covered the
architecture, the trust model for the AI layer, the statistical testing and the tests.

Python · pandas/numpy · Anthropic API (structured outputs) · pywebview · vanilla JS/SVG · pytest

## License

[PolyForm Noncommercial 1.0.0](LICENSE). You're welcome to read the code, run it, learn from it and
change it for personal, educational or other noncommercial use. Selling it, or using it in a paid
product or service, isn't allowed without written permission. This makes the project
source-available rather than open source.
