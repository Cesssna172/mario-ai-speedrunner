"""Run the current single-agent smoke test using the checked ROM and profile."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                str(Path(__file__).resolve().parents[1] / "main.py"),
                "doctor",
                "--agents",
                "1",
                *sys.argv[1:],
            ]
        )
    )
