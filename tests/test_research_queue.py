"""CPU tests for scripts/cluster/board.py Vercel Board integration."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/cluster"))
import board
import submit


class FakeVercelBoard:
    """In-memory mock of the `vb --json` CLI subset used by `scripts/cluster/board.py`."""

    def __init__(self) -> None:
        self._next_id = 1
        self.tasks: dict[str, dict] = {}
        self.by_idem: dict[str, str] = {}
        self.replies: dict[str, list[dict]] = {}

    def _new_id(self) -> str:
        tid = str(self._next_id)
        self._next_id += 1
        return tid

    def _parse_flags(self, args: list[str]) -> tuple[list[str], dict[str, list[str]]]:
        pos: list[str] = []
        flags: dict[str, list[str]] = {}
        i = 0
        while i < len(args):
            tok = args[i]
            if tok.startswith("--"):
                if tok in {"--json"}:
                    i += 1
                    continue
                if i + 1 < len(args) and not args[i + 1].startswith("--"):
                    flags.setdefault(tok, []).append(args[i + 1])
                    i += 2
                else:
                    flags.setdefault(tok, []).append("true")
                    i += 1
            else:
                pos.append(tok)
                i += 1
        return pos, flags

    def __call__(self, argv: list[str], *, capture_json: bool = True):
        pos, flags = self._parse_flags(argv)
        if pos[0] == "read":
            tid = pos[1]
            return {"message": self.tasks[tid], "replies": self.replies.get(tid, [])}
        if pos[0] == "reply":
            tid, text = pos[1], pos[2]
            idem = flags.get("--idempotency-key", [None])[0]
            if idem and idem in self.by_idem:
                rid = self.by_idem[idem]
                return {"message": {"id": rid, "text": text}, "outcome": "posted"}
            rid = self._new_id()
            msg = {"id": rid, "re": tid, "text": text}
            self.replies.setdefault(tid, []).append(msg)
            if idem:
                self.by_idem[idem] = rid
            return {"message": msg, "outcome": "posted"}
        assert pos[0] == "tasks", f"Unexpected vb call: {argv}"
        sub = (
            pos[1]
            if len(pos) > 1
            and pos[1] in {"create", "claim", "complete", "fail", "cancel", "block", "unblock", "reopen"}
            else "list"
        )
        if sub == "list":
            ch = pos[1] if len(pos) > 1 else None
            wanted_labels = dict(item.split("=", 1) for item in flags.get("--label", []))
            items = []
            for msg in self.tasks.values():
                if ch and msg["channel"] != ch:
                    continue
                if any(msg["labels"].get(k) != v for k, v in wanted_labels.items()):
                    continue
                items.append({"message": msg, "replies": len(self.replies.get(msg["id"], [])), "last": None})
            return {"tasks": items, "cursor": str(self._next_id)}
        if sub == "create":
            ch, text = pos[2], pos[3]
            idem = flags.get("--idempotency-key", [None])[0]
            if idem and idem in self.by_idem:
                return {"task": self.tasks[self.by_idem[idem]], "outcome": "created"}
            labels = dict(item.split("=", 1) for item in flags.get("--label", []))
            needs = flags.get("--needs", [])
            state = "waiting" if any(self.tasks[d]["task"]["state"] != "completed" for d in needs) else "ready"
            tid = self._new_id()
            msg = {
                "id": tid,
                "channel": ch,
                "text": text,
                "labels": {**labels, "board.task": state},
                "task": {"state": state, "needs": needs, "result": None, "reason": None},
            }
            self.tasks[tid] = msg
            if idem:
                self.by_idem[idem] = tid
            return {"task": msg, "outcome": "created"}
        tid = pos[2]
        msg = self.tasks[tid]
        if sub == "block":
            msg["task"]["state"] = "blocked"
            msg["labels"]["board.task"] = "blocked"
            return {"task": msg, "outcome": "blocked"}
        if sub == "unblock":
            msg["task"]["state"] = "ready"
            msg["labels"]["board.task"] = "ready"
            return {"task": msg, "outcome": "unblocked"}
        if sub == "reopen":
            msg["task"]["state"] = "ready"
            msg["labels"]["board.task"] = "ready"
            return {"task": msg, "outcome": "reopened"}
        if sub == "claim":
            assert msg["task"]["state"] == "ready"
            msg["task"]["state"] = "claimed"
            msg["labels"]["board.task"] = "claimed"
            return {"task": msg, "claim": {"epoch": 1, "until": "2099-01-01T00:00:00Z"}}
        if sub == "complete":
            assert msg["task"]["state"] == "claimed"
            msg["task"]["state"] = "completed"
            msg["task"]["result"] = pos[3] if len(pos) > 3 else None
            msg["labels"]["board.task"] = "completed"
            return {"task": msg, "outcome": "completed"}
        if sub == "fail":
            assert msg["task"]["state"] == "claimed"
            msg["task"]["state"] = "failed"
            msg["task"]["reason"] = pos[3]
            msg["labels"]["board.task"] = "failed"
            return {"task": msg, "outcome": "failed"}
        if sub == "cancel":
            msg["task"]["state"] = "canceled"
            msg["task"]["reason"] = pos[3]
            msg["labels"]["board.task"] = "canceled"
            return {"task": msg, "outcome": "canceled"}
        raise AssertionError(f"Unhandled subcommand {sub}")


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "HOME", tmp_path)
    monkeypatch.setattr(board, "CONFIG_PATH", tmp_path / "board.json")
    fake_board = FakeVercelBoard()
    monkeypatch.setattr(board, "run_vb", fake_board)

    def no_remote(*args, **kwargs):
        raise AssertionError("Unexpected SSH in test")

    monkeypatch.setattr(submit, "_ssh", no_remote)
    return fake_board


def test_vercel_board_routing_and_lifecycle(isolate, tmp_path, monkeypatch):
    monkeypatch.delenv("BOARD_URL", raising=False)
    monkeypatch.delenv("NEDO_BOARD_SCOPE", raising=False)
    (tmp_path / "board.json").write_text(json.dumps({"scope": "team-x", "channel": "nedo"}))
    assert board._board_routing_args(["tasks", "nedo"]) == ["--scope", "team-x"]
    assert board._board_routing_args(["tasks", "--scope", "other"]) == []
    assert board._board_routing_args(["help"]) == []

    parent = isolate(["tasks", "create", "nedo", "Test alpha_n"])["task"]["id"]
    job = "a" * 64
    tid = board.register(job, "shell-w8", parent_task=parent, prefix="batch")
    # Idempotent re-register returns same task without duplicating replies
    assert board.register(job, "shell-w8", parent_task=parent, prefix="batch") == tid
    assert isolate.tasks[tid]["task"]["state"] == "blocked"
    assert len(isolate.replies[parent]) == 1

    settled = board.finish(job, "complete", "/tmp/summary.json", task_id=tid, parent_task=parent, name="shell-w8")
    assert settled["task_id"] == tid
    assert settled["review_id"] is not None
    assert isolate.tasks[tid]["task"]["state"] == "completed"
    review = isolate.tasks[settled["review_id"]]
    assert review["task"]["needs"] == [tid] and review["task"]["state"] == "ready"
    # Second finish is idempotent
    settled2 = board.finish(job, "complete", "/tmp/summary.json", task_id=tid, parent_task=parent, name="shell-w8")
    assert settled2 == settled
    assert len(isolate.tasks) == 3
    assert len(isolate.replies[parent]) == 2


def test_vercel_board_live_serve_roundtrip(tmp_path, monkeypatch):
    """Exercise the real `@vercel/board` (`vb`) CLI against an ephemeral `vb serve` instance."""
    vb_path = shutil.which("vb") or str(Path.home() / ".local/share/mise/shims/vb")
    if not Path(vb_path).exists():
        pytest.skip("vb CLI not installed")

    monkeypatch.undo()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    exe, env = board._vb_executable()
    proc = subprocess.Popen(
        [exe, "serve", "--port", str(port), "--dir", str(tmp_path / "bdata"), "--no-inspect", "--no-open"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/api/board"
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(url, timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        else:
            pytest.fail("vb serve failed to start")

        monkeypatch.setenv("BOARD_URL", url)
        monkeypatch.setenv("NEDO_BOARD_CHANNEL", "nedo")
        job = "b" * 64
        tid = board.register(job, "live-smoke", prefix="batch")
        assert board.register(job, "live-smoke", prefix="batch") == tid
        done = board.finish(job, "complete", "/tmp/live-summary.json", task_id=tid, name="live-smoke")
        assert done["task_id"] == tid and done["review_id"] is not None
        listing = board.run_vb(["tasks", "nedo", "--state", "all"])
        states = {row["message"]["id"]: row["message"]["task"]["state"] for row in listing["tasks"]}
        assert states[tid] == "completed"
        assert states[done["review_id"]] == "ready"
    finally:
        proc.terminate()
        proc.wait(timeout=5)
