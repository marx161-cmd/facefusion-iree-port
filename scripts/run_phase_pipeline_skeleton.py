#!/usr/bin/env python3
"""Skeleton for an interruptible FaceFusion/IREE phase pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any


def emit(event: str, **fields: Any) -> None:
    print(json.dumps({"event": event, "time": time.time(), **fields}, sort_keys=True), flush=True)


def run_command(name: str, command: list[str]) -> None:
    emit("phase_start", phase=name, command=command)
    process = subprocess.run(command, text=True)
    if process.returncode != 0:
        raise SystemExit(process.returncode)
    emit("phase_done", phase=name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--phase-runner", required=True, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()

    frames = args.work_dir / "frames"
    swapped = args.work_dir / "swapped"
    frames.mkdir(parents=True, exist_ok=True)
    swapped.mkdir(parents=True, exist_ok=True)

    run_command("extract", [args.ffmpeg, "-i", str(args.target), str(frames / "frame_%08d.png")])
    run_command("swap", [str(args.phase_runner), "--phase", "swap", "--source", str(args.source), "--frames", str(frames), "--output", str(swapped)])
    run_command("assemble", [args.ffmpeg, "-framerate", "25", "-i", str(swapped / "frame_%08d.png"), str(args.output)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
