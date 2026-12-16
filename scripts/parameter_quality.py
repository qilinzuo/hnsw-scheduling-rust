#!/usr/bin/env python3
"""Run independent synthetic or SIFT small parameter grids; emit complete CSV."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
from prepare_siftsmall import FILES

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=["synthetic", "siftsmall"])
parser.add_argument("--data-dir", type=Path)
parser.add_argument("--metadata", type=Path, required=True)
parser.add_argument("--verify-workspaces", action="store_true", help="also compare preallocated and reused visited storage bit-for-bit")
args = parser.parse_args()
env = dict(os.environ, HNSW_VERIFY_WORKSPACES="1" if args.verify_workspaces else "0")
data_paths = {}
if args.dataset == "siftsmall":
    if args.data_dir is None:
        parser.error("siftsmall requires --data-dir")
    data_paths = {name: args.data_dir / name for name in FILES}
    for name, path in data_paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
            raise SystemExit(f"data hash mismatch: {name}")
    env["HNSW_SIFT_DIR"] = str(args.data_dir.resolve())
source_paths = sorted((root / "src").glob("*.rs")) + [root / "Cargo.toml", root / "Cargo.lock", Path(__file__).resolve(), root / "scripts/prepare_siftsmall.py"]
def snapshot():
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}

hashes = snapshot()
test = "independent_synthetic_parameters" if args.dataset == "synthetic" else "siftsmall_parameters"
started = time.monotonic()
result = subprocess.run(["cargo", "test", "--locked", "--offline", "--release", "--lib", test,
                         "--", "--ignored", "--nocapture"], cwd=root, env=env, text=True, capture_output=True)
sys.stderr.write(result.stderr)
if result.returncode:
    sys.stderr.write(result.stdout)
    raise SystemExit(result.returncode)
rows = [line.removeprefix("PARAM_CSV,") for line in result.stdout.splitlines() if line.startswith("PARAM_CSV,")]
expected = 540 if args.dataset == "synthetic" else 90
if len(rows) != expected + 1:
    raise SystemExit(f"expected header and {expected} rows, got {len(rows)}")
text = "\n".join(rows) + "\n"
parsed = list(csv.DictReader(io.StringIO(text)))
keys = [(r["dataset"], r["seed"], r["order"], r["m"], r["ef_construction"], r["ef_search"]) for r in parsed]
if len(set(keys)) != expected or snapshot() != hashes:
    raise SystemExit("duplicate configurations or source changed during audit")
for name, path in data_paths.items():
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise SystemExit("dataset changed during audit")
metadata = {"dataset": args.dataset, "workspace_verification": args.verify_workspaces, "data_sha256": FILES if data_paths else {},
            "source_sha256": hashes, "csv_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=root, text=True),
            "rustc": subprocess.check_output(["rustc", "-Vv"], text=True), "platform": platform.platform(),
            "rows": expected, "audit_elapsed_seconds": time.monotonic() - started,
            "scope": "quality only; ef=n checks first four queries, other rows use full query set"}
args.metadata.write_text(json.dumps(metadata, indent=2) + "\n")
sys.stdout.write(text)
