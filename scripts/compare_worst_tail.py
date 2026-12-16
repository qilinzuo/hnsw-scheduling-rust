#!/usr/bin/env python3
"""Alternate a saved baseline and the current result-maintenance benchmark."""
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
parser.add_argument("--pairs", type=int, default=6)
parser.add_argument("--optimization", choices=["worst-tail", "result-heap", "reuse-scores"], default="worst-tail")
parser.add_argument("--queries", type=int, default=24)
parser.add_argument("--repeats", type=int, default=20)
args = parser.parse_args()
if args.pairs < 2 or args.queries < 1 or args.repeats < 1:
    parser.error("at least two pairs required")
baseline_variant, candidate_variant = {"worst-tail": ("linear", "tail"), "result-heap": ("sorted-vector", "result-heap"), "reuse-scores": ("rescore", "cached-scores")}[args.optimization]
base_manifest = json.loads(args.baseline_manifest.read_text())
baseline_sha = hashlib.sha256(args.baseline.read_bytes()).hexdigest()
if baseline_sha != base_manifest["binary_sha256"]:
    raise SystemExit("baseline binary hash mismatch")
paths = sorted((root / "src").glob("*.rs")) + sorted((root / "benches").glob("*.rs")) + [root / "Cargo.toml", root / "Cargo.lock", Path(__file__).resolve()]
def hashes():
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}

source_sha = hashes()
output = args.output_dir.resolve()
output.mkdir(parents=True, exist_ok=True)
build = subprocess.run(["cargo", "build", "--locked", "--offline", "--release", "--bench", "baseline", "--message-format=json"], cwd=root, capture_output=True, text=True, check=True)
sys.stderr.write(build.stderr)
artifacts = [json.loads(line) for line in build.stdout.splitlines() if line.startswith("{")]
candidate = next(entry["executable"] for entry in artifacts if entry.get("reason") == "compiler-artifact" and entry.get("target", {}).get("name") == "baseline" and entry.get("executable"))
binaries = {baseline_variant: str(args.baseline.resolve()), candidate_variant: candidate}
env = dict(os.environ, HNSW_QUERY_STATS="1")
env.pop("HNSW_PROFILE_SECONDS", None)
measurements = []
counts_by_config = {}
traces_by_config = {}
for ef in [32, 128, 512]:
    for pair in range(args.pairs):
        order = [baseline_variant, candidate_variant] if pair % 2 == 0 else [candidate_variant, baseline_variant]
        for position, variant in enumerate(order):
            revision = base_manifest["source_sha256"]["src/hnsw.rs"] if variant == baseline_variant else source_sha["src/hnsw.rs"]
            run_env = dict(env, HNSW_RESEARCH_COMMIT=f"{variant}-{revision[:12]}")
            if args.optimization == "reuse-scores":
                run_env["HNSW_QUERY_TRACE"] = "1"
            command = [binaries[variant], "2048", "64", str(args.queries), str(ef), "10", str(args.repeats), "42", "16", "64"]
            result = subprocess.run(command, cwd=root, env=run_env, capture_output=True, text=True, check=True)
            summary = list(csv.DictReader(io.StringIO(result.stdout)))
            if len(summary) != 1:
                raise SystemExit("expected one latency summary")
            measurements.append({"variant": variant, "pair": pair, "position": position, **summary[0]})
            text = "\n".join(line.removeprefix("QUERY_STATS_CSV,") for line in result.stderr.splitlines() if line.startswith("QUERY_STATS_CSV,")) + "\n"
            counts = list(csv.DictReader(io.StringIO(text)))
            if len(counts) != args.queries:
                raise SystemExit("incomplete counts")
            key = (ef, variant)
            if key in counts_by_config and counts_by_config[key] != counts:
                raise SystemExit("counts changed across repeated processes")
            counts_by_config[key] = counts
            (output / f"counts-{ef}-{variant}.csv").write_text(text)
            if args.optimization == "reuse-scores":
                trace = "\n".join(line for line in result.stderr.splitlines() if line.startswith("QUERY_TRACE,")) + "\n"
                if len(trace.splitlines()) != args.queries:
                    raise SystemExit("incomplete result trace")
                if key in traces_by_config and traces_by_config[key] != trace:
                    raise SystemExit("result trace changed between repeated processes")
                traces_by_config[key] = trace
                (output / f"trace-{ef}-{variant}.txt").write_text(trace)
    for before, after in zip(counts_by_config[ef, baseline_variant], counts_by_config[ef, candidate_variant]):
        changed = {"worst-tail": {"worst_score_items"}, "result-heap": {"prune_calls", "prune_input_items"}, "reuse-scores": {"distance_evaluations", "final_distance_evaluations", "record_lookups", "final_sort_items"}}[args.optimization]
        if not before.keys() <= after.keys():
            raise SystemExit("baseline counter missing from candidate")
        for key in before:
            if key not in changed and before[key] != after[key]:
                raise SystemExit(f"logical operation changed: ef={ef}, query={before['query']}, {key}")
        if int(after["worst_score_items"]) != int(after["worst_score_calls"]):
            raise SystemExit("tail should inspect exactly one score per nonempty call")
        if args.optimization == "result-heap":
            if int(after["prune_calls"]) != 0 or int(after["prune_input_items"]) != 0:
                raise SystemExit("result heap must not sort after each admission")
            if int(after["result_heap_pushes"]) != int(after["result_admissions"]) + 1:
                raise SystemExit("incorrect heap push count")
            if int(after["result_heap_pushes"]) - int(after["result_heap_pops"]) != int(after["candidate_output_sort_items"]):
                raise SystemExit("incorrect heap eviction count")
        if args.optimization == "reuse-scores":
            if int(after["final_distance_evaluations"]) != 0 or int(after["final_sort_items"]) != 0:
                raise SystemExit("cached scores still re-score or re-sort output")
            for field in ["distance_evaluations", "record_lookups"]:
                if int(before[field]) - int(after[field]) != int(before["final_distance_evaluations"]):
                    raise SystemExit("unexpected reduction in search-stage work")
    if args.optimization == "reuse-scores" and traces_by_config[ef, baseline_variant] != traces_by_config[ef, candidate_variant]:
        raise SystemExit("returned IDs or FP32 score bits changed")
    for pair in range(args.pairs):
        paired = [r for r in measurements if int(r["ef_search"]) == ef and r["pair"] == pair]
        if paired[0]["recall"] != paired[1]["recall"]:
            raise SystemExit("recall changed in pair")
if hashes() != source_sha or hashlib.sha256(args.baseline.read_bytes()).hexdigest() != baseline_sha:
    raise SystemExit("source or baseline changed during comparison")
with (output / "latency.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(measurements[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(measurements)
metadata = {"baseline": base_manifest, "candidate_source_sha256": source_sha,
            "candidate_binary_sha256": hashlib.sha256(Path(candidate).read_bytes()).hexdigest(),
            "optimization": args.optimization, "queries": args.queries, "repeats": args.repeats, "pairs": args.pairs, "order": "AB on even pairs, BA on odd pairs", "platform": platform.platform(),
            "rustc": subprocess.check_output(["rustc", "-Vv"], text=True),
            "scope": "uniform synthetic; separate deterministic rebuilds, same config; counts untimed; no sampling during comparison",
            "artifact_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.suffix in {".csv", ".txt"}}}
(output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
for ef in [32, 128, 512]:
    ratios = []
    for pair in range(args.pairs):
        rows = {r["variant"]: r for r in measurements if r["pair"] == pair and int(r["ef_search"]) == ef}
        ratios.append(float(rows[candidate_variant]["qps"]) / float(rows[baseline_variant]["qps"]))
    print(json.dumps({"ef_search": ef, "paired_qps_ratio_median": statistics.median(ratios), "min": min(ratios), "max": max(ratios)}))
