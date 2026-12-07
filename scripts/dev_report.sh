#!/bin/bash

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPORT_DIR="$ROOT_DIR/reports"
REPORT_FILE="$REPORT_DIR/dev_report.txt"
TEST_OUTPUT="$(mktemp)"

cd "$ROOT_DIR" || exit 1

mkdir -p "$REPORT_DIR"

{
    echo "=================================================="
    echo "TRADING BOT - DEVELOPMENT REPORT"
    echo "Erstellt: $(date)"
    echo "=================================================="

    echo
    echo "===== GIT STATUS ====="
    git status --short --branch

    echo
    echo "===== CURRENT COMMIT ====="
    git log -1 --oneline

    echo
    echo "===== TRACKED CHANGES ====="
    git diff --stat

    echo
    echo "===== PYTHON VERSION ====="
    .venv/bin/python --version 2>&1

    echo
    echo "===== PIP VERSION ====="
    .venv/bin/python -m pip --version 2>&1

    echo
    echo "===== INSTALLED PACKAGES ====="
    .venv/bin/python -m pip list --format=freeze 2>&1

    echo
    echo "===== PROJECT STRUCTURE ====="
    find . -maxdepth 2 -type f \
        \( -name "*.py" -o -name "*.toml" -o -name "*.ini" -o -name "*.md" \) \
        ! -path "./.venv/*" \
        ! -path "./.git/*" \
        ! -name "*credential*" \
        ! -name ".env*" \
        | sort

    echo
    echo "===== TEST SUITE ====="
    echo "Executing: .venv/bin/python -m pytest -q"

} > "$REPORT_FILE"

if .venv/bin/python -m pytest -q > "$TEST_OUTPUT" 2>&1; then
    {
        echo
        echo "TEST RESULT: SUCCESS"
        cat "$TEST_OUTPUT"
    } >> "$REPORT_FILE"
else
    TEST_EXIT_CODE=$?
    {
        echo
        echo "TEST RESULT: FAILED (exit code $TEST_EXIT_CODE)"
        cat "$TEST_OUTPUT"
    } >> "$REPORT_FILE"
fi

rm -f "$TEST_OUTPUT"

echo
echo "Report created:"
echo "$REPORT_FILE"
echo
echo "===== TEST SUMMARY ====="
tail -n 8 "$REPORT_FILE"
