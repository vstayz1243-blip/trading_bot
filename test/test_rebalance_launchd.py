import plistlib
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path("scripts/rebalance_launchd.sh").resolve()

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def fake_repo(tmp_path, rebalance=True, portfolio=True):
    (tmp_path / "main.py").write_text('choices=("rebalance", "llm")' if rebalance else "old")
    venv = tmp_path / ".venv" / "bin"
    venv.mkdir(parents=True)
    python = venv / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    if portfolio:
        (tmp_path / "portfolio.json").write_text("{}")
    return tmp_path


def run(*args):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True)


def test_print_shows_a_weekday_job_that_runs_the_dry_run_bot_once(tmp_path):
    repo = fake_repo(tmp_path)

    result = run("--print", "--repo", str(repo), "--time", "22:45")

    assert result.returncode == 0, result.stderr
    plist = plistlib.loads(result.stdout.encode())
    assert plist["WorkingDirectory"] == str(repo.resolve())
    assert plist["ProgramArguments"][1:] == ["main.py", "--once", "--portfolio", "portfolio.json"]
    assert [entry["Weekday"] for entry in plist["StartCalendarInterval"]] == [1, 2, 3, 4, 5]
    assert {(e["Hour"], e["Minute"]) for e in plist["StartCalendarInterval"]} == {(22, 45)}


@pytest.mark.parametrize(
    "kwargs, args",
    [
        ({"rebalance": False}, ()),
        ({"portfolio": False}, ()),
        ({}, ("--time", "25:00")),
    ],
)
def test_print_refuses_an_unsuitable_checkout(tmp_path, kwargs, args):
    repo = fake_repo(tmp_path, **kwargs)
    result = run("--print", "--repo", str(repo), *args)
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
