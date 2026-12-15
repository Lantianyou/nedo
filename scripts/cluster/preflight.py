"""Shared run-name validation and canonical content-digest helpers for cluster jobs."""

from __future__ import annotations

import hashlib
import json
import re


def valid_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", name):
        raise ValueError(f"Invalid run name {name!r}")
    return name


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()
