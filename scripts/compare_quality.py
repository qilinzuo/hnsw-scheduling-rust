#!/usr/bin/env python3
"""Run the frozen-original vs repaired graph audit; emit only CSV to stdout."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
command = [
    "cargo", "test", "--locked", "--offline", "--release", "--lib",
    "quality_audit_against_original_and_flat", "--", "--ignored", "--nocapture",
]
result = subprocess.run(command, cwd=root, text=True, capture_output=True)
sys.stderr.write(result.stderr)
if result.returncode:
    sys.stderr.write(result.stdout)
    raise SystemExit(result.returncode)
rows = [line.removeprefix("QUALITY_CSV,") for line in result.stdout.splitlines()
        if line.startswith("QUALITY_CSV,")]
if len(rows) != 49:
    sys.stderr.write(result.stdout)
    raise SystemExit(f"expected header and 48 audit rows, got {len(rows)}")
print("\n".join(rows))
