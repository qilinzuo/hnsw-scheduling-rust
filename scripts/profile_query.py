#!/usr/bin/env python3
"""Collect untimed operation counts, ordinary latency runs, and macOS samples."""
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
parser.add_argument("--sample-seconds", type=int, default=3)
parser.add_argument("sizes", type=int, nargs="*", help="N dimension queries ef k repeats seed M efConstruction")
args = parser.parse_args()
values = [2048, 64, 24, 512, 10, 10, 42, 16, 64]
if len(args.sizes) > len(values) or args.runs < 1 or args.sample_seconds < 1:
    parser.error("invalid number of sizes, runs, or sample seconds")
values[:len(args.sizes)] = args.sizes
n, dimension, queries, ef, k, repeats, seed, m, efc = values
if min(n, dimension, queries, ef, k, repeats, m, efc) < 1 or efc < m or seed < 0:
    parser.error("positive sizes, nonnegative seed, and efConstruction >= M required")
output = args.output_dir.resolve()
output.mkdir(parents=True, exist_ok=True)
paths = sorted((root / "src").glob("*.rs")) + sorted((root / "benches").glob("*.rs")) + [root / "Cargo.toml", root / "Cargo.lock", Path(__file__).resolve()]
def hashes():
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}

source_hashes = hashes()
build = subprocess.run(["cargo", "build", "--locked", "--offline", "--release", "--bench", "baseline", "--message-format=json"], cwd=root, text=True, capture_output=True)
sys.stderr.write(build.stderr)
if build.returncode:
    raise SystemExit(build.returncode)
artifacts = [json.loads(line) for line in build.stdout.splitlines() if line.startswith("{")]
executables = [entry["executable"] for entry in artifacts if entry.get("reason") == "compiler-artifact" and entry.get("target", {}).get("name") == "baseline" and entry.get("executable")]
if len(executables) != 1:
    raise SystemExit("unable to identify baseline executable")
command = [executables[0], *map(str, values)]
env = dict(os.environ)
env.pop("HNSW_PROFILE_SECONDS", None)
env.pop("HNSW_QUERY_STATS", None)
env["HNSW_RESEARCH_COMMIT"] = "worktree-" + source_hashes["src/hnsw.rs"][:12]
latency = []
reference_counts = None
for run in range(args.runs):
    run_env = dict(env, HNSW_QUERY_STATS="1")
    result = subprocess.run(command, cwd=root, env=run_env, text=True, capture_output=True, check=True)
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    if len(rows) != 1:
        raise SystemExit("expected one latency summary")
    latency.append({"run": run, **rows[0]})
    counts = "\n".join(line.removeprefix("QUERY_STATS_CSV,") for line in result.stderr.splitlines() if line.startswith("QUERY_STATS_CSV,")) + "\n"
    if len(list(csv.DictReader(io.StringIO(counts)))) != queries:
        raise SystemExit("incomplete query counts")
    if reference_counts is not None and counts != reference_counts:
        raise SystemExit("logical query counts changed between processes")
    reference_counts = counts
(output / "counts.csv").write_text(reference_counts)
with (output / "latency.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(latency[0]))
    writer.writeheader()
    writer.writerows(latency)

sampling = {"status": "unavailable", "reason": "macOS sample not available"}
if platform.system() == "Darwin" and Path("/usr/bin/sample").exists():
    profile_env = dict(env, HNSW_PROFILE_SECONDS=str(args.sample_seconds + 2))
    process = subprocess.Popen(command, cwd=root, env=profile_env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    before = []
    for line in process.stderr:
        before.append(line)
        if line.strip() == "PROFILE_READY":
            break
    else:
        process.wait()
        raise SystemExit("query-only sampling phase did not start: " + "".join(before))
    sampled = subprocess.run(["/usr/bin/sample", str(process.pid), str(args.sample_seconds), "1", "-file", str(output / "sample.txt")], text=True, capture_output=True)
    stdout, stderr = process.communicate(timeout=args.sample_seconds + 30)
    (output / "sample-command.txt").write_text(sampled.stdout + sampled.stderr)
    success = sampled.returncode == 0 and (output / "sample.txt").exists() and (output / "sample.txt").stat().st_size > 0
    sampling = {"status": "collected" if success else "failed", "returncode": sampled.returncode,
                "query_process_returncode": process.returncode, "duration_seconds": args.sample_seconds,
                "interval_ms": 1, "scope": "ordinary search loop only; sampled run excluded from latency.csv"}
if hashes() != source_hashes:
    raise SystemExit("source changed during profiling; result is not finalized")
metadata = {"source_sha256": source_hashes,
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=root, text=True),
            "rustc": subprocess.check_output(["rustc", "-Vv"], text=True), "platform": platform.platform(),
            "command": command, "runs": args.runs, "sampling": sampling,
            "scope": "synthetic uniform only; counts are outside latency; each process rebuilds deterministic topology",
            "artifact_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in output.iterdir() if path.name in ["counts.csv", "latency.csv", "sample.txt", "sample-command.txt"]}}
(output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps({"output_directory": str(output), "sampling": sampling, "recall": [r["recall"] for r in latency]}))
