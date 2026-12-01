#!/bin/bash
# Builds "Market Analyst.app" one folder up, with the code bundled inside it.
# Re-run after changing any code so the app picks up the changes.
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
APP="$(dirname "$SRC")/Market Analyst.app"
RES="$APP/Contents/Resources"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$RES/app"
rsync -a --exclude __pycache__ "$SRC/analyst" "$RES/app/"
cp "$SRC/requirements.txt" "$SRC/config.example.json" "$RES/app/"

ICONSET="$(mktemp -d)/AppIcon.iconset"; mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z $s $s "$SRC/analyst/ui/icon.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  sips -z $((s*2)) $((s*2)) "$SRC/analyst/ui/icon.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$RES/AppIcon.icns"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Market Analyst</string>
  <key>CFBundleDisplayName</key><string>Market Analyst</string>
  <key>CFBundleIdentifier</key><string>local.market-analyst</string>
  <key>CFBundleExecutable</key><string>Market Analyst</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

cat > "$APP/Contents/MacOS/Market Analyst" <<'LAUNCH'
#!/bin/bash
# Code runs from inside this app; your data and the Python environment live in Application Support.
# Finder may start this script under Rosetta on Apple Silicon, where Apple's Python won't launch.
if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" = "1" ]; then exec arch -arm64 /bin/bash "$0" "$@"; fi
RES="$(cd "$(dirname "$0")/../Resources/app" && pwd)"
SUPPORT="$HOME/Library/Application Support/Market Analyst"
OLD="$HOME/Library/Application Support/Futures Analyst"   # the app's old name: carry settings and history over
[ -d "$OLD" ] && [ ! -e "$SUPPORT" ] && mv "$OLD" "$SUPPORT"
VENV="$SUPPORT/venv"
alert() { osascript -e 'on run argv' -e 'display alert "Market Analyst" message (item 1 of argv)' -e 'end run' "$1"; }
mkdir -p "$SUPPORT"
if ! "$VENV/bin/python" -c "import webview, yfinance, anthropic, qrcode" >/dev/null 2>&1; then
  osascript -e 'display notification "First launch: setting up (about a minute)..." with title "Market Analyst"'
  { rm -rf "$VENV" && /usr/bin/python3 -m venv "$VENV" && "$VENV/bin/pip" install -q --upgrade pip \
      && "$VENV/bin/pip" install -q -r "$RES/requirements.txt"; } > "$SUPPORT/setup.log" 2>&1 \
    || { alert "Setup failed. Details: ~/Library/Application Support/Market Analyst/setup.log"; exit 1; }
fi
[ -f "$SUPPORT/config.json" ] || cp "$RES/config.example.json" "$SUPPORT/config.json"
export PYTHONWARNINGS=ignore FA_HOME="$SUPPORT"
cd "$RES"
exec "$VENV/bin/python" -m analyst.gui >> "$SUPPORT/app.log" 2>&1
LAUNCH
chmod +x "$APP/Contents/MacOS/Market Analyst"
touch "$APP"
echo "Built $APP"
