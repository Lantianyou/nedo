#!/usr/bin/env python3
"""Unified NeDO First-Principles Benchmark CLI.

Examples:
  # Build & cache Float64 refs + RTX-4090 PCG/Newton baselines across 6 cluster GPUs:
  .venv/bin/python scripts/bench.py --cluster --build-baselines --profile standard

  # Fast 60-90s gate check for a checkpoint across 6 cluster GPUs:
  .venv/bin/python scripts/bench.py --cluster --profile fast --ckpt /data/shared/runs/.../weights_ema_001000.pt --name exp1_1k

  # Full K=15,30 Protocol A+B + K-scaling + vs PCG/Newton comparison (~2-3 min):
  .venv/bin/python scripts/bench.py --cluster --profile standard --ckpt /data/shared/runs/.../weights_ema_003000.pt --name exp1_3k
"""
from __future__ import annotations

import sys

from nedo.benchmark.unified_bench import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
