#!/usr/bin/env bash
# Install, show or remove a macOS launchd job that writes the weekly
# Markdown summary of the dry-run rebalancing bot every Friday evening,
# after the daily rebalancing job (scripts/rebalance_launchd.sh, 22:30).
#
#   scripts/summary_launchd.sh --print     [--repo DIR] [--time HH:MM] [--portfolio FILE | --no-reconcile]
#   scripts/summary_launchd.sh --install   [--repo DIR] [--time HH:MM] [--portfolio FILE | --no-reconcile]
#   scripts/summary_launchd.sh --uninstall
#
# The job runs
#   .venv/bin/python -m backtesting.cli summary --report-dir reports/rebalance
#     --days 7 --out reports/rebalance/weekly-summary-{date}.md
#     --reconcile portfolio.json
# in the repository; {date} becomes the last day of the week (YYYY-MM-DD).
# --reconcile (added when the portfolio file, default portfolio.json, exists
# and the checkout has the reconcile command; --no-reconcile leaves it out)
# also writes reports/rebalance/reconcile-{date}.md and adds its result to
# the summary. Both only read the verified plans, journals and snapshots:
# they contact no broker and submit no order. The console output goes to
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
PORTFOLIO="portfolio.json"
RECONCILE=1
ACTION=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --print|--install|--uninstall) ACTION="$1"; shift ;;
    --repo) REPO="$(cd "$2" && pwd)"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --portfolio) PORTFOLIO="$2"; shift 2 ;;
    --no-reconcile) RECONCILE=0; shift ;;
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

xml_escape() {
  printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'
}

# The paths go into XML, so escape their special characters.
XML_REPO="$(xml_escape "$REPO")"

RECONCILE_ARGS=""
if [[ "$RECONCILE" == 1 ]]; then
  # A relative portfolio path is relative to the repository (the job's
  # working directory).
  if [[ "$PORTFOLIO" == /* ]]; then PORTFOLIO_PATH="$PORTFOLIO"; else PORTFOLIO_PATH="$REPO/$PORTFOLIO"; fi
  if ! grep -q 'RECONCILE_COMMAND = "reconcile"' "$REPO/backtesting/cli.py" 2>/dev/null; then
    echo "Note: the checkout has no reconcile command; the job writes the summary only." >&2
  elif [[ ! -f "$PORTFOLIO_PATH" ]]; then
    echo "Note: $PORTFOLIO_PATH does not exist; the job writes the summary only." >&2
  else
    RECONCILE_ARGS="
    <string>--reconcile</string>
    <string>$(xml_escape "$PORTFOLIO")</string>"
  fi
fi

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
    <string>${REPORT_DIR}/weekly-summary-{date}.md</string>${RECONCILE_ARGS}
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
