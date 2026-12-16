#!/usr/bin/env python3
"""Compare prior/fresh/preallocated/reused visited storage with balanced order."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import statistics
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--baseline", type=Path, required=True)
parser.add_argument("--baseline-manifest", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--rounds", type=int, default=8)
parser.add_argument("--queries", type=int, default=256)
parser.add_argument("--repeats", type=int, default=6)
args = parser.parse_args()
if args.rounds < 4 or args.rounds % 4 or min(args.queries, args.repeats) < 1:
    parser.error("rounds must be a positive multiple of four, and sizes positive")
output = args.output_dir.resolve()
if output.exists() and any(output.iterdir()):
    parser.error("use a new or empty output directory")
output.mkdir(parents=True, exist_ok=True)
base = json.loads(args.baseline_manifest.read_text())
baseline_sha = hashlib.sha256(args.baseline.read_bytes()).hexdigest()
if baseline_sha != base["binary_sha256"]:
    raise SystemExit("baseline binary SHA-256 mismatch")
paths = sorted((root / "src").glob("*.rs")) + sorted((root / "benches").glob("*.rs")) + [root / "Cargo.toml", root / "Cargo.lock", Path(__file__).resolve()]
def snapshot():
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

hashes = snapshot()
build = subprocess.run(["cargo", "build", "--locked", "--offline", "--release", "--bench", "baseline", "--message-format=json"], cwd=root, capture_output=True, text=True, check=True)
sys.stderr.write(build.stderr)
artifacts = [json.loads(line) for line in build.stdout.splitlines() if line.startswith("{")]
binary = next(x["executable"] for x in artifacts if x.get("reason") == "compiler-artifact" and x.get("target", {}).get("name") == "baseline" and x.get("executable"))
# Each variant occurs once in every position and once before each other variant
# in a four-round block. The order repeats rather than cherry-picking runs.
orders = [
    ["prior", "fresh", "reused", "preallocated"],
    ["fresh", "preallocated", "prior", "reused"],
    ["preallocated", "reused", "fresh", "prior"],
    ["reused", "prior", "preallocated", "fresh"],
]
env = dict(os.environ, HNSW_QUERY_TRACE="1", HNSW_QUERY_STATS="1")
env.pop("HNSW_PROFILE_SECONDS", None)
env.pop("HNSW_WORKSPACE", None)
rows = []
counts = {}
reference_traces = {}
for ef in [32, 128, 512]:
    for iteration in range(args.rounds):
        for position, variant in enumerate(orders[iteration % 4]):
            run_env = dict(env)
            if variant != "prior":
                run_env["HNSW_WORKSPACE"] = variant
            revision = base["source_sha256"]["src/hnsw.rs"] if variant == "prior" else hashes["src/hnsw.rs"]
            run_env["HNSW_RESEARCH_COMMIT"] = f"{variant}-{revision[:12]}"
            executable = str(args.baseline.resolve()) if variant == "prior" else binary
            result = subprocess.run([executable, "2048", "64", str(args.queries), str(ef), "10", str(args.repeats), "42", "16", "64"], cwd=root, env=run_env, capture_output=True, text=True, check=True)
            measured = list(csv.DictReader(io.StringIO(result.stdout)))
            if len(measured) != 1:
                raise SystemExit("incomplete latency summary")
            info_text = "\n".join(line.removeprefix("WORKSPACE_INFO,") for line in result.stderr.splitlines() if line.startswith("WORKSPACE_INFO,"))
            info = list(csv.DictReader(io.StringIO(info_text)))
            if variant != "prior" and (len(info) != 1 or info[0]["mode"] != variant):
                raise SystemExit("workspace mode was not applied")
            startup = info[0] if info else {}
            rows.append({"variant": variant, "round": iteration, "position": position,
                         "capacity_hint": startup.get("capacity_hint", ""),
                         "retained_capacity": startup.get("retained_capacity", ""),
                         "first_query_us": startup.get("first_query_us", ""), **measured[0]})
            trace = "\n".join(line for line in result.stderr.splitlines() if line.startswith("QUERY_TRACE,")) + "\n"
            if len(trace.splitlines()) != args.queries:
                raise SystemExit("incomplete query trace")
            if ef not in reference_traces:
                reference_traces[ef] = trace
                (output / f"trace-{ef}.txt").write_text(trace)
            if trace != reference_traces[ef]:
                raise SystemExit(f"returned IDs or FP32 score bits changed: {variant}/{ef}")
            text = "\n".join(line.removeprefix("QUERY_STATS_CSV,") for line in result.stderr.splitlines() if line.startswith("QUERY_STATS_CSV,")) + "\n"
            operations = list(csv.DictReader(io.StringIO(text)))
            if len(operations) != args.queries:
                raise SystemExit("incomplete query counts")
            key = (ef, variant)
            if key in counts and counts[key] != operations:
                raise SystemExit("query counts changed across process repeats")
            counts[key] = operations
            (output / f"counts-{ef}-{variant}.csv").write_text(text)
        recalls = {r["recall"] for r in rows if int(r["ef_search"]) == ef and r["round"] == iteration}
        if len(recalls) != 1:
            raise SystemExit("recall differs within round")
        if iteration % 4 == 3:
            print(f"completed ef={ef}, rounds={iteration + 1}/{args.rounds}", file=sys.stderr, flush=True)
    for variant in ["fresh", "preallocated", "reused"]:
        for prior, current in zip(counts[ef, "prior"], counts[ef, variant]):
            if any(current[k] != value for k, value in prior.items()):
                raise SystemExit(f"navigation or distance work changed: {variant}/{ef}")
            if int(current["visited_capacity"]) < int(current["newly_visited_nodes"]):
                raise SystemExit("visited capacity below discovered node count")
            if variant == "reused" and int(current["visited_capacity_growths"]) != 0:
                raise SystemExit("warmed reused storage unexpectedly grew")
if snapshot() != hashes or hashlib.sha256(args.baseline.read_bytes()).hexdigest() != baseline_sha:
    raise SystemExit("source or baseline changed during measurement")
with (output / "latency.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
meta = {"baseline": base, "source_sha256": hashes, "binary_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=root, text=True),
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True), "platform": platform.platform(),
        "rounds": args.rounds, "queries": args.queries, "repeats": args.repeats, "orders": orders,
        "scope": "uniform synthetic hot queries; preallocation/free inside fresh per-query call; reused clear inside query, final workspace drop outside batch; first_query_us is unallocated-workspace startup, not cold CPU/cache latency",
        "capacity_hint": "min(N, 2 * max(k, ef)); reserve hint only, not a visitation limit",
        "artifact_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.suffix in {".csv", ".txt"}}}
(output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
for ef in [32, 128, 512]:
    for variant, reference in [("fresh", "prior"), ("preallocated", "fresh"), ("reused", "fresh")]:
        ratios = []
        for iteration in range(args.rounds):
            batch = {r["variant"]: r for r in rows if int(r["ef_search"]) == ef and r["round"] == iteration}
            ratios.append(float(batch[variant]["qps"]) / float(batch[reference]["qps"]))
        print(json.dumps({"ef": ef, "variant": variant, "reference": reference,
                          "paired_qps_ratio_median": statistics.median(ratios), "min": min(ratios), "max": max(ratios)}))
