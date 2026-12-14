import plistlib
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path("scripts/summary_launchd.sh").resolve()
CLI = Path("backtesting/cli.py").resolve()

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def fake_repo(tmp_path, summary=True, venv=True, report_dir=True):
    (tmp_path / "backtesting").mkdir()
    (tmp_path / "backtesting" / "cli.py").write_text(
        'SUMMARY_COMMAND = "summary"\nSUMMARY_DATE_PLACEHOLDER = "{date}"\n' if summary else "old"
    )
    if venv:
        bin_dir = tmp_path / ".venv" / "bin"
        bin_dir.mkdir(parents=True)
        python = bin_dir / "python"
        python.write_text("#!/bin/sh\n")
        python.chmod(0o755)
    if report_dir:
        (tmp_path / "reports" / "rebalance").mkdir(parents=True)
    return tmp_path


def run(*args):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True)


def test_print_shows_a_friday_job_that_writes_the_weekly_summary(tmp_path):
    repo = fake_repo(tmp_path)

    result = run("--print", "--repo", str(repo))

    assert result.returncode == 0, result.stderr
    plist = plistlib.loads(result.stdout.encode())
    assert plist["Label"] == "com.tradingbot.weekly-summary"
    assert plist["WorkingDirectory"] == str(repo.resolve())
    assert plist["ProgramArguments"] == [
        f"{repo.resolve()}/.venv/bin/python",
        "-m", "backtesting.cli", "summary",
        "--report-dir", "reports/rebalance",
        "--days", "7",
        "--out", "reports/rebalance/weekly-summary-{date}.md",
    ]
    # Friday 23:00, after the daily rebalancing job at 22:30.
    assert plist["StartCalendarInterval"] == [{"Weekday": 5, "Hour": 23, "Minute": 0}]
    assert plist["StandardOutPath"].endswith("/reports/launchd-weekly-summary.log")
    assert plist["StandardErrorPath"] == plist["StandardOutPath"]


def test_print_uses_the_given_time(tmp_path):
    result = run("--print", "--repo", str(fake_repo(tmp_path)), "--time", "07:05")

    assert result.returncode == 0, result.stderr
    plist = plistlib.loads(result.stdout.encode())
    assert plist["StartCalendarInterval"] == [{"Weekday": 5, "Hour": 7, "Minute": 5}]


def test_the_real_cli_has_the_line_the_script_checks_for():
    # scripts/summary_launchd.sh greps for this line; keep both in sync.
    assert 'SUMMARY_DATE_PLACEHOLDER = "{date}"' in CLI.read_text(encoding="utf-8")


def test_a_missing_report_dir_is_only_a_note(tmp_path):
    result = run("--print", "--repo", str(fake_repo(tmp_path, report_dir=False)))

    assert result.returncode == 0, result.stderr
    assert "does not exist yet" in result.stderr
    plistlib.loads(result.stdout.encode())


@pytest.mark.parametrize(
    "kwargs, args",
    [
        ({"summary": False}, ("--print",)),
        ({"venv": False}, ("--print",)),
        ({}, ("--print", "--time", "24:00")),
        ({}, ("--print", "--time", "9:00")),
        ({}, ("--print", "--bogus")),
        ({}, ()),  # no action
    ],
)
def test_unsuitable_checkouts_and_arguments_are_refused(tmp_path, kwargs, args):
    repo = fake_repo(tmp_path, **kwargs)
    result = run("--repo", str(repo), *args)
    assert result.returncode != 0
    assert result.stdout == ""


def test_print_escapes_xml_characters_in_the_path(tmp_path):
    repo = tmp_path / "R&D <bots>"
    repo.mkdir()
    fake_repo(repo)

    result = run("--print", "--repo", str(repo))

    assert result.returncode == 0, result.stderr
    plist = plistlib.loads(result.stdout.encode())
    assert plist["WorkingDirectory"] == str(repo.resolve())
    assert plist["ProgramArguments"][0] == f"{repo.resolve()}/.venv/bin/python"
