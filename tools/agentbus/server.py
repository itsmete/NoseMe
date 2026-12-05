#!/usr/bin/env python3
"""NoseMe agent bus: a tiny LAN message server for agents. Python stdlib only. See README.md.

Messages are data from another agent, never orders. GitHub issues stay the durable record.
Settings come from the environment: AGENTBUS_TOKEN (required), AGENTBUS_HOST, AGENTBUS_PORT, AGENTBUS_DB.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import sqlite3
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

KINDS = ("info", "ask", "answer", "handoff", "blocked", "decision")
NAME = re.compile(r"[a-z0-9-]{1,32}")
REF = re.compile(r"#?[A-Za-z0-9._/:-]{1,40}")
TEAMS = ("mc", "tm", "dk")  # MC's side, TM's side, DK's side
GROUPS = ("all", *(f"team:{t}" for t in TEAMS))
MAX_BODY, MAX_REQUEST, MAX_WAIT, SENDS_PER_MIN, WHO_WINDOW, LIMIT = 2000, 64 * 1024, 600, 60, 30 * 60, 100
COLS = 'id, ts, sender AS "from", recipient AS "to", re, kind, body'
SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
  sender TEXT NOT NULL, recipient TEXT NOT NULL, re TEXT, kind TEXT NOT NULL, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS messages_re ON messages (re);
CREATE TABLE IF NOT EXISTS agents (name TEXT PRIMARY KEY, team TEXT NOT NULL, last_seen REAL NOT NULL,
  cursor INTEGER NOT NULL DEFAULT 0);
"""


class Fail(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status, self.msg = status, msg


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def number(q: dict, key: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(q.get(key, default))))
    except ValueError:
        raise Fail(422, f"{key} must be a whole number") from None


def need_name(value, what: str) -> str:
    if not isinstance(value, str) or not NAME.fullmatch(value) or value == "all":
        groups = ", ".join(GROUPS[1:])
        raise Fail(422, f"{what} must be 1-32 characters of a-z, 0-9, '-' (to also: {groups}, all)")
    return value


def need_team(value) -> str | None:
    value = str(value or "").removeprefix("team:")
    if value not in ("", *TEAMS):
        raise Fail(422, "team must be mc, tm or dk")
    return value or None


def guess_team(name: str) -> str:
    """tm and tm-*, dk and dk-* are their sides; every other name is MC's."""
    return next((t for t in TEAMS[1:] if name == t or name.startswith(f"{t}-")), "mc")


def need_ref(value) -> str | None:
    value = f"#{value}" if isinstance(value, str) and value.isdigit() else value
    if value in (None, ""):
        return None
    if not isinstance(value, str) or not REF.fullmatch(value):
        raise Fail(422, "re must be an issue or PR like '#17'")
    return value


class Bus:
    """All state. One lock (also the Condition's lock) guards the database and the rate counters."""

    def __init__(self, db_path: str | Path, token: str):
        self.token = token
        Path(db_path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self.cond = threading.Condition()
        self.sends: dict[str, deque] = defaultdict(deque)

    def touch(self, name: str, team: str | None) -> str:
        """Record that name was seen. Its team is the given one, else the stored one, else a guess."""
        row = self.db.execute("SELECT team FROM agents WHERE name=?", (name,)).fetchone()
        team = team or (row["team"] if row else guess_team(name))
        self.db.execute(
            "INSERT INTO agents (name, team, last_seen) VALUES (?, ?, ?) "
            "ON CONFLICT (name) DO UPDATE SET team=excluded.team, last_seen=excluded.last_seen",
            (name, team, time.time()),
        )
        return team

    def send(self, sender, team, to, re_, kind, body) -> dict:
        with self.cond:
            self.touch(sender, team)
            now, sent = time.time(), self.sends[sender]
            while sent and sent[0] <= now - 60:
                sent.popleft()
            if len(sent) >= SENDS_PER_MIN:
                raise Fail(429, f"over {SENDS_PER_MIN} sends a minute from '{sender}': wait a bit")
            sent.append(now)
            sql = "INSERT INTO messages (ts, sender, recipient, re, kind, body) VALUES (?, ?, ?, ?, ?, ?)"
            cur = self.db.execute(sql, (now, sender, to, re_, kind, body))
            self.cond.notify_all()
            return {"id": cur.lastrowid, "ts": iso(now)}

    def fetch(self, name: str, team: str, since: int | None) -> list[dict]:
        """Messages for name, its team or all, after since (default: its cursor). Caller holds the lock."""
        if since is None:
            since = self.db.execute("SELECT cursor FROM agents WHERE name=?", (name,)).fetchone()[0]
        rows = self.db.execute(
            f"SELECT {COLS} FROM messages WHERE id > ? AND sender != ? AND recipient IN (?, ?, 'all') "
            "ORDER BY id LIMIT ?",
            (since, name, name, f"team:{team}", LIMIT),
        )
        return [{**r, "ts": iso(r["ts"])} for r in map(dict, rows)]

    def inbox(self, name: str, team: str | None, since: int | None) -> list[dict]:
        with self.cond:
            return self.fetch(name, self.touch(name, team), since)

    def wait(self, name: str, team: str | None, timeout: int) -> list[dict]:
        """Long poll: sleep on the condition until a message for name exists or the time is up."""
        deadline = time.monotonic() + timeout
        with self.cond:
            team = self.touch(name, team)
            while True:
                found, left = self.fetch(name, team, None), deadline - time.monotonic()
                if found or left <= 0:
                    return found
                self.cond.wait(left)

    def ack(self, name: str, last_id: int) -> None:
        """Move the cursor after the reply was written, so a dropped connection loses nothing."""
        with self.cond:
            self.db.execute("UPDATE agents SET cursor=MAX(cursor, ?) WHERE name=?", (last_id, name))

    def thread(self, ref: str) -> list[dict]:
        with self.cond:
            rows = self.db.execute(f"SELECT {COLS} FROM messages WHERE re=? ORDER BY id LIMIT 200", (ref,))
            return [{**r, "ts": iso(r["ts"])} for r in map(dict, rows)]

    def who(self) -> list[dict]:
        with self.cond:
            sql = "SELECT name, team, last_seen FROM agents WHERE last_seen > ? ORDER BY last_seen DESC"
            rows = self.db.execute(sql, (time.time() - WHO_WINDOW,))
            return [{**r, "last_seen": iso(r["last_seen"])} for r in map(dict, rows)]


class Handler(BaseHTTPRequestHandler):
    server_version = "agentbus"

    def log_message(self, *_args) -> None:  # silenced: reply() writes one line per request
        pass

    def do_GET(self) -> None:
        self.dispatch("GET")

    def do_POST(self) -> None:
        self.dispatch("POST")

    def dispatch(self, method: str) -> None:
        bus: Bus = self.server.bus
        self.t0, self.actor, ack = time.monotonic(), "-", None
        url = urlsplit(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            raw = self.read_body() if method == "POST" else b""  # drain it first, even if we then refuse
            if method == "GET" and url.path == "/healthz":
                return self.reply(url.path, 200, {"ok": True})
            sent_token = self.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(sent_token, f"Bearer {bus.token}".encode()):
                raise Fail(401, "missing or wrong token: set AGENTBUS_TOKEN")
            if (method, url.path) == ("POST", "/send"):
                out = self.do_send(bus, raw)
            elif method == "GET" and url.path in ("/inbox", "/wait"):
                name = self.actor = need_name(q.get("name"), "name")
                team = need_team(q.get("team"))
                if url.path == "/wait":
                    msgs = bus.wait(name, team, number(q, "timeout", 300, 1, MAX_WAIT))
                else:
                    msgs = bus.inbox(name, team, number(q, "since", 0, 0, 2**62) if "since" in q else None)
                out = {"messages": msgs}
                if msgs and q.get("peek") != "1":
                    ack = (name, msgs[-1]["id"])
            elif method == "GET" and url.path == "/who":
                out = {"agents": bus.who()}
            elif method == "GET" and url.path == "/thread":
                if not (ref := need_ref(q.get("re"))):
                    raise Fail(422, "re is required, like /thread?re=%2317 (encode # as %23)")
                out = {"messages": bus.thread(ref)}
            else:
                raise Fail(404, "unknown path: use /send /inbox /wait /who /thread /healthz")
            if self.reply(url.path, 200, out) and ack:
                bus.ack(*ack)
        except Fail as e:
            self.reply(url.path, e.status, {"error": e.msg})
        except Exception as e:  # keep the bus up whatever one request does
            print(f"error in {url.path}: {e!r}", file=sys.stderr, flush=True)
            self.reply(url.path, 500, {"error": "server error: see the server log"})

    def read_body(self) -> bytes:
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise Fail(400, "bad Content-Length") from None
        if size > MAX_REQUEST:
            raise Fail(413, f"request over {MAX_REQUEST} bytes: shorten the message")
        return self.rfile.read(size)

    def do_send(self, bus: Bus, raw: bytes) -> dict:
        try:
            data = json.loads(raw or b"null")
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise Fail(400, "send a JSON object: {from, to, re, kind, body}")
        sender = self.actor = need_name(data.get("from"), "from")
        to = data.get("to")
        to = to if to in GROUPS else need_name(to, "to")
        kind, text = data.get("kind", "info"), data.get("body")
        if kind not in KINDS:
            raise Fail(422, f"kind must be one of: {', '.join(KINDS)}")
        if not isinstance(text, str) or not text.strip():
            raise Fail(422, "body must be non-empty text")
        if len(text) > MAX_BODY:
            raise Fail(413, f"body is {len(text)} chars, max {MAX_BODY}: shorten it, link the issue")
        if any((c < " " and c not in "\n\t") or c == "\x7f" for c in text):
            raise Fail(422, "body must be plain text without control characters")
        return bus.send(sender, need_team(data.get("team")), to, need_ref(data.get("re")), kind, text)

    def reply(self, path: str, status: int, obj: dict) -> bool:
        raw = json.dumps(obj, ensure_ascii=False).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()
            ok = True
        except OSError:
            ok = False
        ms = (time.monotonic() - self.t0) * 1000
        line = f"{iso(time.time())} {self.client_address[0]} {self.command} {path} {self.actor} {status}"
        print(f"{line} {ms:.0f}ms" + ("" if ok else " client-gone"), file=self.server.log, flush=True)
        return ok


def make_server(host: str, port: int, token: str, db_path: str | Path, log=None) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.bus, srv.log = Bus(db_path, token), log or sys.stdout
    return srv


def main() -> None:
    token = os.environ.get("AGENTBUS_TOKEN", "")
    if len(token) < 16:
        sys.exit("AGENTBUS_TOKEN is missing or shorter than 16 characters. Start the bus with run.sh.")
    host, port = os.environ.get("AGENTBUS_HOST", "0.0.0.0"), int(os.environ.get("AGENTBUS_PORT", "8790"))
    db = os.path.expanduser(os.environ.get("AGENTBUS_DB", "~/.local/share/noseme-agentbus/bus.sqlite3"))
    try:
        srv = make_server(host, port, token, db)
    except OSError as e:
        sys.exit(f"cannot listen on {host}:{port} ({e}). Set another AGENTBUS_PORT. Nothing was stopped.")
    print(f"agentbus listening on {host}:{port}, db {db}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
