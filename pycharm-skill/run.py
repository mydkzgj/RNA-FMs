#!/usr/bin/env python3
"""Project-local wrapper for the PyCharm remote-run helper."""

from pathlib import Path
import runpy
import sys


def main():
    root = Path(__file__).resolve().parent
    script = root / "scripts" / "pycharm_remote_run.py"
    if not script.exists():
        sys.stderr.write(f"Missing helper script: {script}\n")
        return 1
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
