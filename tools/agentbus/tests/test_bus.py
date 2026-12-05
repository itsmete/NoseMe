"""The `bus` command line against a real server: two agents are two names in two calls or two processes."""

import io
import os
import re
import subprocess
import sys
import time

import pytest
from conftest import TOKEN, TOOL, load


@pytest.fixture
def cli(url, monkeypatch, capsys):
    bus = load("bus")
    for key, value in {"ENV_FILE": "/nonexistent", "URL": url, "TOKEN": TOKEN}.items():
        monkeypatch.setenv(f"AGENTBUS_{key}", value)

    def run(*argv, name="main"):
        monkeypatch.setenv("AGENTBUS_NAME", name)
        try:
            code = bus.main(list(argv))
        except SystemExit as e:
            code = 1 if isinstance(e.code, str) else e.code
            return code, str(e.code)
        return code, capsys.readouterr().out.strip()

    return run


def test_one_agent_sends_and_the_other_reads_one_compact_line(cli):
    assert cli("send", "backend", "--re", "#16", "--kind", "ask", "need", "the", "contract") == (
        0,
        "sent #1 to backend",
    )
    code, out = cli("inbox", name="backend")
    assert code == 0 and re.fullmatch(r"#1 \d\d:\d\d main -> backend \[ask\] re #16: need the contract", out)
    assert cli("inbox", name="backend") == (0, "no new messages")


def test_text_can_come_from_stdin_and_lines_are_joined(cli, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("first\n\n  second\n"))
    cli("send", "all")
    assert cli("inbox", name="backend")[1].endswith("[info]: first / second")


def test_thread_and_who_print_one_line_each(cli):
    cli("send", "backend", "--re", "17", "hello")
    assert cli("thread", "#17")[1].endswith("main -> backend [info] re #17: hello")
    assert re.fullmatch(r"main \(mc\) seen \d\d:\d\d", cli("who")[1])


@pytest.mark.parametrize(
    ("env", "argv", "message"),
    [
        ({"AGENTBUS_TOKEN": "wrong"}, ("inbox",), "401"),
        ({"AGENTBUS_URL": "http://127.0.0.1:1"}, ("inbox",), "cannot reach"),
        ({"AGENTBUS_URL": ""}, ("who",), "AGENTBUS_URL is not set"),
        ({}, ("send", "backend", "x" * 2001), "2001 chars"),
        ({}, ("send", "Bad Name", "hi"), "422"),
    ],
)
def test_errors_are_one_plain_line_that_says_what_to_do(cli, monkeypatch, env, argv, message):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    code, text = cli(*argv)
    assert code == 1 and message in text and "\n" not in text and "Traceback" not in text


def test_a_waiting_process_wakes_when_another_process_sends_and_times_out_with_exit_2(cli, url):
    env = {**os.environ, "AGENTBUS_NAME": "backend"}
    bus = [sys.executable, str(TOOL / "bus")]
    quiet = subprocess.run(
        [*bus, "wait", "--timeout", "1"], env=env, capture_output=True, text=True, timeout=10
    )
    assert (quiet.returncode, quiet.stdout.strip()) == (2, "no new messages after 1s")
    waiter = subprocess.Popen([*bus, "wait"], env=env, stdout=subprocess.PIPE, text=True)
    time.sleep(0.5)
    cli("send", "backend", "--kind", "handoff", "ready")
    out, _ = waiter.communicate(timeout=5)
    assert waiter.returncode == 0 and out.strip().endswith("main -> backend [handoff]: ready")


def test_settings_come_from_the_env_file_and_the_environment_wins(cli, monkeypatch, tmp_path, url):
    settings = tmp_path / "agentbus.env"
    settings.write_text(f"# comment\nexport AGENTBUS_URL='{url}'\nAGENTBUS_TOKEN={TOKEN}\n")
    monkeypatch.setenv("AGENTBUS_ENV_FILE", str(settings))
    monkeypatch.delenv("AGENTBUS_URL")
    assert cli("who")[0] == 0
    monkeypatch.setenv("AGENTBUS_TOKEN", "wrong")
    assert "401" in cli("who")[1]
