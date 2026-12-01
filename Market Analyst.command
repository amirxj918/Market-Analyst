#!/bin/bash
# Double-click to open the Market Analyst menu in Terminal.
cd "$(dirname "$0")" || exit 1
export PYTHONWARNINGS=ignore
PY=.venv/bin/python

# First run (or after moving the folder): make sure the environment works.
if ! "$PY" -c "import yfinance, anthropic" >/dev/null 2>&1; then
  echo "Setting up (one time, about a minute)..."
  rm -rf .venv && python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements.txt || {
    echo "Setup failed."; read -r -p "Press Return to close."; exit 1; }
fi
SUPPORT="$HOME/Library/Application Support/Market Analyst"
OLD="$HOME/Library/Application Support/Futures Analyst"   # the app's old name: carry settings and history over
[ -d "$OLD" ] && [ ! -e "$SUPPORT" ] && mv "$OLD" "$SUPPORT"
mkdir -p "$SUPPORT"
[ -f "$SUPPORT/config.json" ] || cp config.example.json "$SUPPORT/config.json"

while true; do
  echo
  echo "=== Market Analyst ==="
  echo "  Symbols: built-in futures (NQ, MES, GC...) or any Yahoo ticker (AAPL, SPY, BTC-USD, EURUSD=X)"
  echo "  1) Brief on a symbol"
  echo "  2) Brief without AI (free, rules only)"
  echo "  3) Watch a symbol (alerts; Ctrl+C to stop)"
  echo "  4) Score past predictions"
  echo "  5) List built-in futures"
  echo "  q) Quit"
  read -r -p "Choose: " choice
  case "$choice" in
    1) read -r -p "Symbol: " s; "$PY" -m analyst brief "$s" ;;
    2) read -r -p "Symbol: " s; "$PY" -m analyst brief "$s" --no-ai ;;
    3) read -r -p "Symbol: " s; "$PY" -m analyst watch "$s" ;;
    4) "$PY" -m analyst score ;;
    5) "$PY" -m analyst symbols ;;
    q|Q) exit 0 ;;
    *) echo "Pick 1-5 or q." ;;
  esac
done
