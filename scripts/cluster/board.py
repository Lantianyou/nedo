"""Thin adapter for official Vercel Board (`vb` from `@vercel/board`).

No custom database or task-state implementation lives here: all tasks, threads,
leases, dependencies, and claims are managed by Vercel Board (`vb`).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HOME = Path(os.environ.get("NEDO_HOME", Path.home() / ".local/share/nedo"))
CONFIG_PATH = HOME / "board.json"
DEFAULT_CHANNEL = "nedo"
EXECUTOR_PROFILE = "nedo-executor"

_GLOBAL_BOARD_FLAGS = frozenset({"--url", "--scope", "--team"})
_NO_BOARD_COMMANDS = frozenset({"help", "--help", "-h", "--version", "-v", "serve"})


def _load_config() -> dict[str, str]:
    if CONFIG_PATH.is_file():
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if v is not None}
    return {}


def channel() -> str:
    return os.environ.get("NEDO_BOARD_CHANNEL") or _load_config().get("channel") or DEFAULT_CHANNEL


def _vb_executable() -> tuple[str, dict[str, str]]:
    env = dict(os.environ)
    mise_shims = Path.home() / ".local/share/mise/shims"
    mise_node_bin = Path.home() / ".local/share/mise/installs/node/22/bin"
    extra_dirs = [str(p) for p in (mise_shims, mise_node_bin) if p.is_dir()]
    if extra_dirs:
        cur_path = env.get("PATH", "")
        parts = cur_path.split(os.pathsep) if cur_path else []
        missing = [d for d in extra_dirs if d not in parts]
        if missing:
            env["PATH"] = os.pathsep.join([*missing, *parts])

    override = env.get("NEDO_BOARD_BIN")
    if override:
        return override, env
    found = shutil.which("vb", path=env.get("PATH"))
    if found:
        return found, env
    raise FileNotFoundError(
        "Vercel Board CLI 'vb' not found. Install with: npm i -g vercel @vercel/board && vercel login"
    )


def _board_routing_args(argv: list[str]) -> list[str]:
    if os.environ.get("BOARD_URL"):
        return []
    if argv and argv[0] in _NO_BOARD_COMMANDS:
        return []
    for tok in argv:
        flag = tok.split("=", 1)[0]
        if flag in _GLOBAL_BOARD_FLAGS:
            return []
    cfg = _load_config()
    if cfg.get("url"):
        return ["--url", cfg["url"]]
    scope = os.environ.get("NEDO_BOARD_SCOPE") or cfg.get("scope")
    if scope:
        return ["--scope", scope]
    return []


def run_vb(argv: list[str], *, capture_json: bool = True) -> Any:
    exe, env = _vb_executable()
    prefix = [*_board_routing_args(argv)]
    if capture_json and "--json" not in argv:
        prefix.append("--json")
    cmd = [exe, *prefix, *argv]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"vb {' '.join(argv[:3])} failed (exit {proc.returncode}): {detail}")
    if not capture_json:
        return proc.stdout
    return json.loads(proc.stdout)


def _normalize_task_id(task_id: str | None) -> str | None:
    if task_id is None:
        return None
    cleaned = task_id.strip().lstrip("#")
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError(f"Invalid Vercel Board task ID: {task_id!r}")
    return cleaned


def _job_label(job: str) -> str:
    return job[:16]


def register(job: str, name: str, parent_task: str | None = None, prefix: str = "sweep") -> str:
    """Create (idempotently) and hold a cluster execution task on Vercel Board."""
    parent = _normalize_task_id(parent_task)
    ch = channel()
    args = [
        "tasks",
        "create",
        ch,
        f"{prefix}: {name} (job {job[:12]})",
        "--label",
        f"kind={prefix}",
        "--label",
        f"job={_job_label(job)}",
        "--label",
        f"run={name}",
        "--idempotency-key",
        f"{prefix}-{job}",
        "--as",
        EXECUTOR_PROFILE,
    ]
    if parent:
        args.extend(["--label", f"parent={parent}"])
    created = run_vb(args)
    task = created["task"]
    task_id = str(task["id"])
    state = task["task"]["state"]
    if state == "ready":
        run_vb(
            [
                "tasks",
                "block",
                task_id,
                f"Running on cluster (job {job[:12]})",
                "--kind",
                "running",
                "--as",
                EXECUTOR_PROFILE,
            ]
        )
    if parent:
        run_vb(
            [
                "reply",
                parent,
                f"Dispatched {prefix} #{task_id} ({name}, job {job[:12]})",
                "--idempotency-key",
                f"link-{prefix}-{job}",
                "--as",
                EXECUTOR_PROFILE,
            ]
        )
    return task_id


def _find_job_task(job: str, prefix: str | None = None) -> dict[str, Any] | None:
    ch = channel()
    args = ["tasks", ch, "--label", f"job={_job_label(job)}", "--state", "all"]
    if prefix:
        args.extend(["--label", f"kind={prefix}"])
    listing = run_vb(args)
    for entry in listing.get("tasks", []):
        msg = entry["message"]
        if msg.get("labels", {}).get("kind") != "review":
            return msg
    return None


def finish(
    job: str,
    outcome: str,
    evidence: str,
    *,
    task_id: str | None = None,
    parent_task: str | None = None,
    name: str = "",
    prefix: str = "sweep",
) -> dict[str, str | None]:
    """Settle a cluster execution task on Vercel Board and queue a review task on completion."""
    tid = _normalize_task_id(task_id)
    msg: dict[str, Any] | None = None
    if tid:
        msg = run_vb(["read", tid])["message"]
    else:
        msg = _find_job_task(job, prefix=prefix) or _find_job_task(job, prefix=None)
        if not msg:
            return {"task_id": None, "review_id": None}
        tid = str(msg["id"])

    state = msg["task"]["state"]
    parent = _normalize_task_id(parent_task) or msg.get("labels", {}).get("parent")
    run_label = name or msg.get("labels", {}).get("run") or job[:12]

    if outcome == "complete":
        if state == "blocked":
            run_vb(["tasks", "unblock", tid, "--as", EXECUTOR_PROFILE])
            state = "ready"
        elif state == "failed":
            run_vb(["tasks", "reopen", tid, "--as", EXECUTOR_PROFILE])
            state = "ready"
        if state == "ready":
            run_vb(["tasks", "claim", tid, "--as", EXECUTOR_PROFILE])
            run_vb(["tasks", "complete", tid, evidence, "--as", EXECUTOR_PROFILE])
    elif outcome == "cancelled":
        if state not in {"completed", "canceled"}:
            run_vb(["tasks", "cancel", tid, evidence, "--as", EXECUTOR_PROFILE])
    else:
        if state == "blocked":
            run_vb(["tasks", "unblock", tid, "--as", EXECUTOR_PROFILE])
            state = "ready"
        if state == "ready":
            run_vb(["tasks", "claim", tid, "--as", EXECUTOR_PROFILE])
            run_vb(["tasks", "fail", tid, evidence, "--as", EXECUTOR_PROFILE])

    review_id: str | None = None
    if outcome == "complete":
        review = run_vb(
            [
                "tasks",
                "create",
                channel(),
                f"Review {prefix} {run_label}: {evidence}",
                "--label",
                "kind=review",
                "--label",
                f"job={_job_label(job)}",
                "--label",
                f"run={run_label}",
                "--needs",
                tid,
                "--idempotency-key",
                f"review-{job}",
                "--as",
                EXECUTOR_PROFILE,
            ]
        )
        review_id = str(review["task"]["id"])

    if parent:
        note = f"Finished {prefix} #{tid} ({outcome}): {evidence}"
        if review_id:
            note += f" · review #{review_id}"
        run_vb(
            [
                "reply",
                parent,
                note,
                "--idempotency-key",
                f"done-{prefix}-{job}",
                "--as",
                EXECUTOR_PROFILE,
            ]
        )

    return {"task_id": tid, "review_id": review_id}


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        raw = ["tasks", channel()]
    exe, env = _vb_executable()
    cmd = [exe, *_board_routing_args(raw), *raw]
    return subprocess.run(cmd, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
