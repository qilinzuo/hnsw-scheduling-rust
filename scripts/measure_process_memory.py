#!/usr/bin/env python3
"""macOS process peak memory: full benchmark or streaming index-only build."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--index-build', action='store_true', help='streaming HNSW build only, including N=0 control; still process peaks')
    args = parser.parse_args()
    target = 'index_memory' if args.index_build else 'batch_staging'
    sizes = [0, 2048, 8192, 32768] if args.index_build else [2048, 8192, 32768]
    if platform.system() != 'Darwin':
        parser.error('requires macOS /usr/bin/time -l')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('output must be empty')
    sources = [ROOT/'Cargo.toml', ROOT/'Cargo.lock', Path(__file__).resolve()]
    for folder in ['src', 'benches', 'research']:
        sources.extend(sorted((ROOT/folder).glob('*.rs')))
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    build = subprocess.run(['cargo', 'bench', '--locked', '--offline', '--bench',
                            target, '--no-run', '--message-format=json'],
                           cwd=ROOT, capture_output=True, text=True, check=True)
    artifacts = [json.loads(line) for line in build.stdout.splitlines() if line.startswith('{')]
    binary = Path(next(a['executable'] for a in artifacts
                       if a.get('target', {}).get('name') == target and a.get('executable')))
    metadata = {'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'sources_sha256': hashes, 'binary_sha256': sha(binary),
                'system': platform.platform(), 'rustc': subprocess.check_output(['rustc', '-Vv'], text=True),
                'workload': {'n': sizes, 'dimension': 64, 'queries': 0 if args.index_build else 16,
                             'ef': 512, 'repeats': 0 if args.index_build else 1, 'seed': 42, 'processes_per_n': 3,
                             'm': 16, 'ef_construction': 64, 'max_level': 6},
                'scope': 'streaming HNSW build process including runtime, allocator and temporary construction work; not exact index bytes or bandwidth' if args.index_build else 'whole process including input, DenseFlat truth, HNSW construction, verification, warmup and queries; not index-only memory or bandwidth',
                'units': {'maximum_resident_set_size': 'bytes', 'peak_memory_footprint': 'bytes'},
                'index_build': args.index_build, 'commands': []}
    env = {k: v for k, v in os.environ.items() if not k.startswith('HNSW_BATCH_')}
    env['HNSW_BATCH_FACTORIAL'] = '1'
    rows = []
    for n in sizes:
        for run in range(3):
            prefix = args.output/f'n{n}-run{run}'
            memory = prefix.with_suffix('.memory').resolve()
            workload = [str(n), '64', '42'] if args.index_build else [str(n), '64', '16', '512', '1', '42', str(run)]
            command = ['/usr/bin/time', '-l', '-o', str(memory), str(binary), *workload]
            metadata['commands'].append(command)
            result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
            prefix.with_suffix('.stdout').write_text(result.stdout)
            prefix.with_suffix('.stderr').write_text(result.stderr)
            if result.returncode:
                raise SystemExit(result.stderr)
            if args.index_build:
                if result.stdout.strip() != f'INDEX_BUILT,{n},64,42,{n}':
                    raise ValueError('build membership/configuration verification missing')
                verified = ['na']
            else:
                verified = re.findall(r'^BATCH_VERIFIED,16,([0-9.]+)$', result.stderr, re.MULTILINE)
            if len(verified) != 1:
                raise ValueError('result/work equality verification missing')
            row = {'n': n, 'run': run, 'recall': verified[0]}
            raw = memory.read_text()
            for label, key in [('maximum resident set size', 'maximum_resident_set_size'),
                               ('peak memory footprint', 'peak_memory_footprint')]:
                values = re.findall(r'^\s*(\d+)\s+'+label+r'\s*$', raw, re.MULTILINE)
                if len(values) != 1 or int(values[0]) <= 0:
                    raise ValueError('missing/invalid macOS memory metric: '+label)
                row[key] = int(values[0])
            rows.append(row)
            print(f'Completed N={n}, process {run+1}/3', flush=True)
    if {str(p.relative_to(ROOT)): sha(p) for p in sources} != hashes or sha(binary) != metadata['binary_sha256']:
        raise ValueError('source/binary changed')
    for n in sizes:
        if len({r['recall'] for r in rows if r['n'] == n}) != 1:
            raise ValueError('recall changed across repetitions')
    with (args.output/'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    main()
