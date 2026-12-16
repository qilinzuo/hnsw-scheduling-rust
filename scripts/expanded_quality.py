#!/usr/bin/env python3
"""Run a deterministic expanded audit; publish CSV only on complete success."""
from pathlib import Path
import subprocess
import sys
import argparse
import hashlib
import json
import platform
import time

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--metadata", type=Path, help="write source hashes and environment JSON")
args = parser.parse_args()
source_paths = sorted((root / "src").glob("*.rs")) + [root / "Cargo.toml", root / "Cargo.lock", Path(__file__).resolve()]
def source_hashes():
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}

hashes = source_hashes()
started = time.monotonic()
result = subprocess.run([
    "cargo", "test", "--locked", "--offline", "--release", "--lib",
    "expanded_quality_matrix", "--", "--ignored", "--nocapture",
], cwd=root, text=True, capture_output=True)
sys.stderr.write(result.stderr)
if result.returncode:
    sys.stderr.write(result.stdout)
    raise SystemExit(result.returncode)
rows = [line.removeprefix("EXPANDED_CSV,") for line in result.stdout.splitlines()
        if line.startswith("EXPANDED_CSV,")]
if len(rows) != 649:
    raise SystemExit(f"expected header and 648 rows, got {len(rows)}")
csv_text = "\n".join(rows) + "\n"
if args.metadata:
    if source_hashes() != hashes:
        raise SystemExit("source changed during audit; no result published")
    metadata = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=root, text=True),
        "source_sha256": hashes,
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "rows": len(rows) - 1,
        "elapsed_seconds": time.monotonic() - started,
        "csv_sha256": hashlib.sha256(csv_text.encode()).hexdigest(),
        "scope": "synthetic quality only; elapsed time is audit wall time, not query latency",
    }
    args.metadata.write_text(json.dumps(metadata, indent=2) + "\n")
sys.stdout.write(csv_text)
