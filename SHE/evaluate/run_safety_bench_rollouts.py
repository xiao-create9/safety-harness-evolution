#!/usr/bin/env python3
"""Public evaluation entry point for generating safety-bench rollouts."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_safety_bench_rollouts import main  # noqa: E402


if __name__ == "__main__":
    main()
