#!/usr/bin/env python3
"""Measure contiguous exact scan and HNSW on the same synthetic queries."""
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

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--runs", type=int, default=3)
args = parser.parse_args()
if args.runs < 2:
    parser.error("at least two process runs required")
output = args.output_dir.resolve()
output.mkdir(parents=True, exist_ok=True)
paths = sorted((root / "src").glob("*.rs")) + sorted((root / "benches").glob("*.rs")) + [root / "Cargo.toml", root / "Cargo.lock", Path(__file__).resolve()]
def snapshot():
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

hashes = snapshot()
build = subprocess.run(["cargo", "build", "--locked", "--offline", "--release", "--bench", "exact_compare", "--message-format=json"], cwd=root, capture_output=True, text=True, check=True)
sys.stderr.write(build.stderr)
artifacts = [json.loads(line) for line in build.stdout.splitlines() if line.startswith("{")]
binary = next(x["executable"] for x in artifacts if x.get("reason") == "compiler-artifact" and x.get("target", {}).get("name") == "exact_compare" and x.get("executable"))
rows = []
for n, dimension in [(2048, 64), (10_000, 128)]:
    for ef in [128, 512]:
        for run in range(args.runs):
            first = "dense" if run % 2 == 0 else "hnsw"
            env = dict(os.environ, HNSW_EXACT_FIRST=first)
            command = [binary, str(n), str(dimension), "256", str(ef), "10", "6", "42", "16", "64"]
            result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, check=True)
            measured = list(csv.DictReader(io.StringIO(result.stdout)))
            if len(measured) != 2 or {r["implementation"] for r in measured} != {"dense-exact", "hnsw"}:
                raise SystemExit("incomplete benchmark output")
            rows.extend({"run": run, "first_algorithm": first, "requested_ef": ef, **r} for r in measured)
            print(f"completed N={n} d={dimension} ef={ef} run={run}", file=sys.stderr)
if snapshot() != hashes:
    raise SystemExit("source changed during comparison")
with (output / "latency.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
meta = {"source_sha256": hashes, "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=root, text=True),
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True), "platform": platform.platform(),
        "binary_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(), "runs": args.runs,
        "scope": "uniform FP32 synthetic; sequential contiguous exact vs HNSW, shared query data in each process; alternating sweep order; recall may differ",
        "csv_sha256": hashlib.sha256((output / "latency.csv").read_bytes()).hexdigest()}
(output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print(output)
