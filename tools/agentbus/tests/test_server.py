"""The bus server over real HTTP. Every test starts its own server with an empty database."""

import threading
import time

import pytest
from conftest import load


def send(call, sender, to, body="hi", **fields):
    return call("POST", "/send", {"from": sender, "to": to, "kind": "info", "body": body, **fields})


def inbox(call, name, query=""):
    return [m["body"] for m in call("GET", f"/inbox?name={name}{query}")[1]["messages"]]


def test_a_message_arrives_once_and_moves_the_cursor(call):
    status, sent = send(call, "main", "backend", "hello", re="#17", kind="ask")
    assert (status, sent["id"]) == (200, 1) and sent["ts"].endswith("Z")
    want = {"id": 1, "ts": sent["ts"], "from": "main", "to": "backend", "re": "#17", "kind": "ask"}
    assert call("GET", "/inbox?name=backend")[1]["messages"] == [want | {"body": "hello"}]
    assert inbox(call, "backend") == []


def test_peek_and_since_read_without_moving_or_replay_after_it(call):
    send(call, "main", "backend", "one")
    assert inbox(call, "backend", "&peek=1") == inbox(call, "backend", "&peek=1") == ["one"]
    assert inbox(call, "backend") == ["one"]
    assert inbox(call, "backend") == []
    assert inbox(call, "backend", "&since=0") == ["one"]


def test_team_and_all_messages_reach_only_their_members_and_never_the_sender(call):
    send(call, "main", "team:tm", "to tm")
    send(call, "main", "all", "to all")
    send(call, "main", "team:mc", "to mc")
    send(call, "main", "team:dk", "to dk")
    assert inbox(call, "tm-orch") == ["to tm", "to all"]
    assert inbox(call, "backend") == ["to all", "to mc"]
    assert inbox(call, "dk-orch") == ["to all", "to dk"]
    assert inbox(call, "main") == []


def test_a_declared_team_beats_the_guess_from_the_name(call):
    send(call, "main", "team:tm", "to tm")
    assert inbox(call, "helper") == []
    assert inbox(call, "helper", "&team=tm") == ["to tm"]


def test_long_poll_wakes_within_one_second_of_a_send(call):
    got = {}

    def waiter():
        got["out"] = call("GET", "/wait?name=backend&timeout=30")
        got["at"] = time.monotonic()

    thread = threading.Thread(target=waiter)
    thread.start()
    time.sleep(0.3)
    sent_at = time.monotonic()
    send(call, "main", "backend", "wake up")
    thread.join(5)
    assert got["at"] - sent_at < 1
    assert [m["body"] for m in got["out"][1]["messages"]] == ["wake up"]


def test_long_poll_returns_empty_when_nothing_comes(call):
    start = time.monotonic()
    assert call("GET", "/wait?name=backend&timeout=1") == (200, {"messages": []})
    assert 0.9 < time.monotonic() - start < 3


@pytest.mark.parametrize("path", ["/inbox?name=x", "/who", "/thread?re=17", "/wait?name=x&timeout=1"])
def test_wrong_or_missing_token_is_refused_but_healthz_is_open(call, path):
    assert call("GET", path, token="wrong")[0] == 401
    assert call("GET", path, token=None)[0] == 401
    assert call("POST", "/send", {"from": "a", "to": "b", "body": "x"}, token="wrong")[0] == 401
    assert call("GET", "/healthz", token=None) == (200, {"ok": True})


def test_body_over_2000_characters_is_refused_and_2000_passes(call):
    assert send(call, "main", "backend", "x" * 2000)[0] == 200
    status, out = send(call, "main", "backend", "x" * 2001)
    assert status == 413 and "2001" in out["error"]
    assert inbox(call, "backend") == ["x" * 2000]


@pytest.mark.parametrize(
    "fields",
    [
        {"sender": "Main"},
        {"sender": "x" * 33},
        {"sender": "all"},
        {"to": "bad name"},
        {"to": "team:xx"},
        {"kind": "shout"},
        {"body": "  "},
        {"body": "a\x00b"},
        {"re": "bad re"},
    ],
)
def test_bad_names_kinds_and_text_are_422(call, fields):
    fields = {"sender": "main", "to": "backend", "body": "hi", "kind": "info"} | fields
    assert send(call, fields.pop("sender"), fields.pop("to"), **fields)[0] == 422


def test_thread_lists_one_issue_in_order_and_accepts_a_bare_number(call):
    send(call, "main", "backend", "first", re="#17")
    send(call, "main", "backend", "other", re="#18")
    send(call, "backend", "main", "second", re="17", kind="answer")
    for query in ("%2317", "17"):
        assert [m["body"] for m in call("GET", f"/thread?re={query}")[1]["messages"]] == ["first", "second"]
    assert call("GET", "/thread")[0] == 422


def test_who_lists_the_names_seen_with_their_team(call):
    send(call, "tm-orch", "main", "hi")
    inbox(call, "backend")
    inbox(call, "dk-12")
    inbox(call, "dkx")  # only dk and dk-* are DK's
    agents = {a["name"]: a["team"] for a in call("GET", "/who")[1]["agents"]}
    assert agents == {"tm-orch": "tm", "backend": "mc", "dk-12": "dk", "dkx": "mc"}


def test_the_61st_send_in_a_minute_from_one_name_is_429(call):
    assert all(send(call, "chatty", "backend")[0] == 200 for _ in range(60))
    assert send(call, "chatty", "backend")[0] == 429
    assert send(call, "quiet", "backend")[0] == 200


@pytest.mark.parametrize("token", [None, "short"])
def test_the_server_refuses_to_start_without_a_real_token(monkeypatch, token):
    monkeypatch.delenv("AGENTBUS_TOKEN", raising=False)
    if token:
        monkeypatch.setenv("AGENTBUS_TOKEN", token)
    with pytest.raises(SystemExit) as exit_info:
        load("server.py").main()
    assert "AGENTBUS_TOKEN" in str(exit_info.value)
