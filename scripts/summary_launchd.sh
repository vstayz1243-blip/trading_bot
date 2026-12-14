#!/usr/bin/env bash
# Install, show or remove a macOS launchd job that writes the weekly
# Markdown summary of the dry-run rebalancing bot every Friday evening,
# after the daily rebalancing job (scripts/rebalance_launchd.sh, 22:30).
#
#   scripts/summary_launchd.sh --print     [--repo DIR] [--time HH:MM]
#   scripts/summary_launchd.sh --install   [--repo DIR] [--time HH:MM]
#   scripts/summary_launchd.sh --uninstall
#
# The job runs
#   .venv/bin/python -m backtesting.cli summary --report-dir reports/rebalance
#     --days 7 --out reports/rebalance/weekly-summary-{date}.md
# in the repository; {date} becomes the last day of the week (YYYY-MM-DD).
# The summary only reads the verified plans and dry-run journals: it
# contacts no broker and submits no order. The console output goes to
# reports/launchd-weekly-summary.log.
# Before installing, the script checks that the checkout has the summary
# command with the {date} placeholder and that the virtualenv exists.
set -euo pipefail

LABEL="com.tradingbot.weekly-summary"
PLIST="${HOME}/Library/LaunchAgents/${LABEL}.plist"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TIME="23:00"
# launchd weekday: 0 and 7 are Sunday, 5 is Friday.
WEEKDAY=5
REPORT_DIR="reports/rebalance"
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
if ! grep -q 'SUMMARY_DATE_PLACEHOLDER = "{date}"' "$REPO/backtesting/cli.py" 2>/dev/null; then
  echo "$REPO/backtesting/cli.py has no summary command with {date}; update the checkout first." >&2
  exit 1
fi
if [[ ! -x "$REPO/.venv/bin/python" ]]; then
  echo "$REPO/.venv/bin/python is missing." >&2
  exit 1
fi
if [[ ! -d "$REPO/$REPORT_DIR" ]]; then
  echo "Note: $REPO/$REPORT_DIR does not exist yet; the summary fails until the daily job has written a report." >&2
fi

# The path goes into XML, so escape its special characters.
XML_REPO="$(printf '%s' "$REPO" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g')"

CONTENT="<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>Label</key><string>${LABEL}</string>
  <key>WorkingDirectory</key><string>${XML_REPO}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${XML_REPO}/.venv/bin/python</string>
    <string>-m</string>
    <string>backtesting.cli</string>
    <string>summary</string>
    <string>--report-dir</string>
    <string>${REPORT_DIR}</string>
    <string>--days</string>
    <string>7</string>
    <string>--out</string>
    <string>${REPORT_DIR}/weekly-summary-{date}.md</string>
  </array>
  <key>StartCalendarInterval</key>
  <array>
    <dict><key>Weekday</key><integer>${WEEKDAY}</integer><key>Hour</key><integer>${HOUR}</integer><key>Minute</key><integer>${MINUTE}</integer></dict>
  </array>
  <key>StandardOutPath</key><string>${XML_REPO}/reports/launchd-weekly-summary.log</string>
  <key>StandardErrorPath</key><string>${XML_REPO}/reports/launchd-weekly-summary.log</string>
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
echo "Installed ${LABEL}: Fridays at ${TIME}, repository ${REPO}."
