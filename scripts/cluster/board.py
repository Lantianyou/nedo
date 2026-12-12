"""Shared research tasks on the T3 server. SQLite stays off the NFS mount."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from preflight import valid_name

HOME = Path(os.environ.get("NEDO_HOME", Path.home() / ".local/share/nedo"))


@contextmanager
def transaction():
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(HOME / "board.sqlite", timeout=30)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS tasks(
                id TEXT PRIMARY KEY, brief TEXT NOT NULL, state TEXT NOT NULL, owner TEXT,
                token TEXT UNIQUE, expires REAL, evidence TEXT, job TEXT UNIQUE)""")
            db.execute("CREATE TABLE IF NOT EXISTS needs(id TEXT, dep TEXT, PRIMARY KEY(id,dep))")
            db.execute("CREATE TABLE IF NOT EXISTS events(at REAL, id TEXT, action TEXT, actor TEXT, detail TEXT)")
            db.execute("""CREATE VIEW IF NOT EXISTS ready AS SELECT id FROM tasks t
                WHERE (state='open' OR (state='claimed' AND expires<=unixepoch()))
                AND NOT EXISTS (SELECT 1 FROM needs n JOIN tasks p ON p.id=n.dep
                                WHERE n.id=t.id AND p.state!='done')""")
            yield db
    finally:
        db.close()


def record(db, key, action, actor, detail=""):
    db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (time.time(), key, action, actor, detail))


def create(db, key, brief, needs=()):
    valid_name(key)
    old = db.execute("SELECT brief FROM tasks WHERE id=?", (key,)).fetchone()
    deps = set(needs)
    if old:
        if old[0] != brief or deps != {r[0] for r in db.execute("SELECT dep FROM needs WHERE id=?", (key,))}:
            raise ValueError(f"Conflicting task {key}")
        return
    for dep in deps:
        if not db.execute("SELECT 1 FROM tasks WHERE id=?", (dep,)).fetchone():
            raise ValueError(f"Missing prerequisite {dep}")
    db.execute("INSERT INTO tasks(id,brief,state) VALUES(?,?,'open')", (key, brief))
    db.executemany("INSERT INTO needs VALUES(?,?)", [(key, d) for d in deps])
    record(db, key, "create", "planner", brief)


def claim(db, owner, key=None, seconds=300):
    if not owner or not 1 <= seconds <= 3600:
        raise ValueError("Expected an owner and lease of 1–3600 seconds")
    row = db.execute(
        """SELECT id,brief FROM tasks WHERE id IN ready AND (? IS NULL OR id=?)
                       ORDER BY rowid LIMIT 1""",
        (key, key),
    ).fetchone()
    if not row:
        raise ValueError("No ready task")
    token = secrets.token_urlsafe(24)
    end = time.time() + seconds
    db.execute("UPDATE tasks SET state='claimed',owner=?,token=?,expires=? WHERE id=?", (owner, token, end, row["id"]))
    record(db, row["id"], "claim", owner)
    return {**dict(row), "token": token, "expires": end}


def settle(db, token, action, detail=""):
    row = db.execute(
        "SELECT * FROM tasks WHERE token=? AND state='claimed' AND expires>?", (token, time.time())
    ).fetchone()
    if not row:
        raise ValueError("Claim lost")
    if action == "renew":
        db.execute("UPDATE tasks SET expires=? WHERE id=?", (time.time() + 300, row["id"]))
    else:
        state = {"release": "open", "complete": "done", "block": "blocked", "submit": "running"}[action]
        if action != "release" and not detail.strip():
            raise ValueError("Evidence, blocker or job ID required")
        db.execute(
            """UPDATE tasks SET token=NULL,expires=NULL,state=?,evidence=?,job=?,
                        owner=CASE WHEN ?='open' THEN NULL ELSE owner END WHERE id=?""",
            (state, detail, detail if action == "submit" else None, state, row["id"]),
        )
    record(db, row["id"], action, row["owner"], detail)
    return row["id"]


def register(job, name, token, prefix="sweep"):
    with transaction() as db:
        existing = db.execute("SELECT id FROM tasks WHERE job=?", (job,)).fetchone()
        if existing:
            if token:
                raise ValueError(f"Already submitted under {existing[0]}. Release the redundant claim.")
            return
        if not token:
            key = prefix + "-" + job
            create(db, key, name)
            token = claim(db, prefix, key)["token"]
        settle(db, token, "submit", job)


def finish(job, outcome, evidence):
    with transaction() as db:
        row = db.execute("SELECT id,state FROM tasks WHERE job=?", (job,)).fetchone()
        if not row or (row["state"] != "running" and not (row["state"] == "blocked" and outcome == "complete")):
            return
        key = row["id"]
        state = "done" if outcome == "complete" else "blocked"
        db.execute("UPDATE tasks SET state=?,evidence=? WHERE id=?", (state, evidence, key))
        record(db, key, outcome, "executor", evidence)
        if state == "done":
            create(db, "review-" + job, "Review diagnostic results and record next decision: " + evidence, [key])


def commands(args):
    with transaction() as db:
        cmd = args.command
        if cmd == "add":
            create(db, args.id, args.brief, args.needs)
        elif cmd == "claim":
            return claim(db, args.owner, args.id, args.seconds)
        elif cmd in {"complete", "release", "block", "renew"}:
            return settle(db, args.token, cmd, args.detail)
        elif cmd == "reopen":
            if not db.execute(
                """UPDATE tasks SET state='open',owner=NULL,job=NULL WHERE id=? AND state='blocked'""", (args.id,)
            ).rowcount:
                raise ValueError("Only a blocked task can be reopened")
            record(db, args.id, cmd, "planner")
        elif cmd == "history":
            return [dict(r) for r in db.execute("SELECT * FROM events WHERE id=? ORDER BY rowid", (args.id,))]
        else:
            return [
                dict(r)
                for r in db.execute("""SELECT id,brief,CASE WHEN id IN ready THEN 'ready'
                WHEN state='open' THEN 'waiting' ELSE state END AS status,
                CASE WHEN id NOT IN ready THEN owner END AS owner,job,evidence,
                (SELECT group_concat(dep) FROM needs WHERE id=t.id) AS needs
                FROM tasks t ORDER BY rowid DESC""")
            ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    for action in ("add", "history", "reopen"):
        q = sub.add_parser(action)
        q.add_argument("id")
        if action == "add":
            q.add_argument("brief")
            q.add_argument("--needs", action="append", default=[])
    q = sub.add_parser("claim")
    q.add_argument("owner")
    q.add_argument("id", nargs="?")
    q.add_argument("--seconds", type=int, default=300)
    for action in ("release", "renew", "complete", "block"):
        q = sub.add_parser(action)
        q.add_argument("token")
        q.add_argument("detail", nargs="?", default="")
    print(json.dumps(commands(p.parse_args()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
