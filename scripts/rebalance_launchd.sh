#!/usr/bin/env bash
# Install, show or remove a macOS launchd job that runs the dry-run
# rebalancing bot once per weekday after the Xetra close.
#
#   scripts/rebalance_launchd.sh --print     [--repo DIR] [--time HH:MM]
#   scripts/rebalance_launchd.sh --install   [--repo DIR] [--time HH:MM]
#   scripts/rebalance_launchd.sh --uninstall
#
# The job runs `.venv/bin/python main.py --once --portfolio portfolio.json`
# in the repository. main.py is locked to DRY_RUN and the rebalancing bot
# sends no orders; it only writes a dry-run journal to the report_dir of the
# portfolio file. The output goes to reports/launchd-rebalance.log.
# Before installing, the script checks that the checkout has the
# rebalancing bot and that portfolio.json and the virtualenv exist.
set -euo pipefail

LABEL="com.tradingbot.rebalance"
PLIST="${HOME}/Library/LaunchAgents/${LABEL}.plist"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TIME="22:30"
ACTION=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --print|--install|--uninstall) ACTION="$1"; shift ;;
    --repo) REPO="$(cd "$2" && pwd)"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$ACTION" ]]; then
  echo "Choose --print, --install or --uninstall." >&2
  exit 2
fi

if [[ "$ACTION" == "--uninstall" ]]; then
  launchctl bootout "gui/$(id -u)" "$PLIST" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Removed ${LABEL}."
  exit 0
fi

if [[ ! "$TIME" =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]]; then
  echo "--time must be HH:MM." >&2
  exit 2
fi
HOUR=$((10#${TIME%%:*}))
MINUTE=$((10#${TIME##*:}))

# Safety and sanity checks on the checkout the job will run.
if ! grep -q '"rebalance"' "$REPO/main.py"; then
  echo "$REPO/main.py has no rebalancing mode; update the checkout first." >&2
  exit 1
fi
if [[ ! -x "$REPO/.venv/bin/python" ]]; then
  echo "$REPO/.venv/bin/python is missing." >&2
  exit 1
fi
if [[ ! -f "$REPO/portfolio.json" ]]; then
  echo "$REPO/portfolio.json is missing (copy examples/portfolio.ucits.json)." >&2
  exit 1
fi

# The path goes into XML, so escape its special characters.
XML_REPO="$(printf '%s' "$REPO" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g')"

CALENDAR=""
for DAY in 1 2 3 4 5; do
  CALENDAR+="    <dict><key>Weekday</key><integer>${DAY}</integer><key>Hour</key><integer>${HOUR}</integer><key>Minute</key><integer>${MINUTE}</integer></dict>
"
done

CONTENT="<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>Label</key><string>${LABEL}</string>
  <key>WorkingDirectory</key><string>${XML_REPO}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${XML_REPO}/.venv/bin/python</string>
    <string>main.py</string>
    <string>--once</string>
    <string>--portfolio</string>
    <string>portfolio.json</string>
  </array>
  <key>StartCalendarInterval</key>
  <array>
${CALENDAR}  </array>
  <key>StandardOutPath</key><string>${XML_REPO}/reports/launchd-rebalance.log</string>
  <key>StandardErrorPath</key><string>${XML_REPO}/reports/launchd-rebalance.log</string>
</dict>
</plist>"

if [[ "$ACTION" == "--print" ]]; then
  printf '%s\n' "$CONTENT"
  exit 0
fi

mkdir -p "$REPO/reports" "$(dirname "$PLIST")"
# Check the new job before the old one is removed.
TMP_PLIST="$(mktemp "${TMPDIR:-/tmp}/${LABEL}.XXXXXX")"
trap 'rm -f "$TMP_PLIST"' EXIT
printf '%s\n' "$CONTENT" > "$TMP_PLIST"
plutil -lint "$TMP_PLIST" >/dev/null
launchctl bootout "gui/$(id -u)" "$PLIST" 2>/dev/null || true
mv "$TMP_PLIST" "$PLIST"
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Installed ${LABEL}: weekdays at ${TIME}, repository ${REPO}."
