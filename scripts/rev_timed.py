#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run a command; record its wall-clock time and peak memory as JSON.

    python scripts/rev_timed.py --out timing.json -- python -m arabemb.train ...
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--meta", default="{}")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.out.exists():
        print(f"skip: {args.out} exists")
        return
    started = time.time()
    code = subprocess.call(command)
    wall = time.time() - started
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    if code != 0:
        sys.exit(code)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "command": command, "meta": json.loads(args.meta),
        "wall_seconds": round(wall, 2),
        "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 2),
        "peak_rss_mb": round(usage.ru_maxrss / 1024, 1)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
