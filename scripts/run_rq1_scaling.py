#!/usr/bin/env python3
"""Run the fixed RQ1 pilot; preserve calibration failures and raw evidence."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--quick', action='store_true', help='pipeline smoke only')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('output directory must be empty')
    build = subprocess.run(['cargo', 'bench', '--locked', '--offline', '--bench',
                            'rq1_scaling', '--no-run', '--message-format=json'],
                           cwd=ROOT, text=True, capture_output=True, check=True)
    artifacts = [json.loads(line) for line in build.stdout.splitlines() if line.startswith('{')]
    executable = next(a['executable'] for a in artifacts
                      if a.get('target', {}).get('name') == 'rq1_scaling' and a.get('executable'))
    cells = [(2048, 64), (8192, 64), (32768, 64), (8192, 16), (8192, 128)]
    if args.quick:
        cells = [(64, 8)]
    sources = [ROOT / 'Cargo.toml', ROOT / 'Cargo.lock', Path(__file__).resolve()]
    for folder in ['src', 'benches', 'research']:
        sources.extend(sorted((ROOT / folder).rglob('*.rs')))
    metadata = {'baseline_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'quick': args.quick, 'runs': args.runs,
                'sources_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                'inputs': 'Counter-based deterministic generation; separate data/calibration/test domains',
                'protocol': {'calibration_queries': 16 if args.quick else 256,
                             'test_queries': 32 if args.quick else 1024,
                             'repeats': 2 if args.quick else 6, 'm': 16, 'ef_construction': 64}}
    collected = {tag: [] for tag in ['RQ1_CAL', 'RQ1_LAT', 'RQ1_TARGET']}
    stable_quality = {}
    for n, dimension in cells:
        for seed in ([42] if args.quick else [7, 42]):
            for run in range(args.runs):
                protocol = metadata['protocol']
                command = [executable, *map(str, [n, dimension, protocol['calibration_queries'],
                           protocol['test_queries'], protocol['repeats'], seed, 16, 64])]
                environment = dict(os.environ, HNSW_RQ1_FIRST=str(run))
                result = subprocess.run(command, cwd=ROOT, env=environment, text=True,
                                        capture_output=True, timeout=600, check=True)
                (args.output / f'n{n}-d{dimension}-s{seed}-r{run}.txt').write_text(result.stdout)
                for tag in collected:
                    lines = [line[len(tag)+1:] for line in result.stdout.splitlines() if line.startswith(tag+',')]
                    rows = list(csv.DictReader(io.StringIO('\n'.join(lines))))
                    assert rows, f'missing {tag}'
                    if tag == 'RQ1_TARGET':
                        assert len(rows) == 2
                        for row in rows:
                            qualified = row['status'] == 'qualified'
                            assert (row['dense_over_hnsw_p50_ratio'] != 'na') == qualified
                            if qualified:
                                assert float(row['test_recall']) >= float(row['target'])
                            key = n, dimension, seed, row['target']
                            observation = tuple(row[k] for k in ['selected_ef', 'test_recall', 'status'])
                            assert stable_quality.setdefault(key, observation) == observation
                    collected[tag].extend(dict(run=run, **row) for row in rows)
                print(f'N={n} d={dimension} seed={seed} run={run+1}/{args.runs}', flush=True)
    for tag, rows in collected.items():
        filename = {'RQ1_CAL': 'calibration.csv', 'RQ1_LAT': 'latency.csv', 'RQ1_TARGET': 'targets.csv'}[tag]
        with (args.output / filename).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    main()
