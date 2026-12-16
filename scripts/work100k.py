"""Collect verified query work or rerun fixed-budget timing without instrumentation."""
import csv
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

from ef100k import validate
from sift100k import digest, prepare

ROOT = Path('docs/experiments/work100k')
SCREEN = ROOT.parent/'ef100k'/'screen'
SEEDS = (11, 22, 33)
HEADER = 'ef,q,hits,distance,bottom_visits,candidate_push,candidate_pop,heap_push,heap_pop,sort_items,expanded'


def select_budget(folder):
    grid = range(8192, 16385, 1024)
    groups = []
    for seed in SEEDS:
        rows = list(csv.DictReader((folder/f'{seed}.csv').read_text().splitlines()))
        if [int(r['ef']) for r in rows] != list(grid) or any(
                r['total'] != '1000' or not 0 <= int(r['hits']) <= 1000 for r in rows):
            raise ValueError('invalid calibration')
        groups.append([int(r['hits']) for r in rows])
    return next(ef for ef, hits in zip(grid, zip(*groups)) if min(hits) >= 950)


def collect(binary, mode, archive, out):
    if mode not in ('work', 'holdout', 'repeat'):
        raise ValueError(mode)
    meta = json.loads((SCREEN/'metadata.json').read_text())
    sha = digest(binary.read_bytes())
    if mode != 'work' and sha != meta['binary']:
        raise ValueError('timing requires original binary')
    q = 256 if mode == 'holdout' else 100
    grid = {'work': meta['budgets'], 'holdout': [select_budget(ROOT/'calibration')],
            'repeat': [4096, 16384]}[mode]
    out.mkdir(parents=True, exist_ok=False)
    (out/'plan.json').write_text(json.dumps(dict(mode=mode, binary=sha, grid=grid, q=q))+'\n')
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        if mode != 'holdout':
            _, test = prepare(archive, tmp)
            subset = struct.pack('<QQ', q, 128) + test[16:16+q*512]
            if digest(subset) != meta['sift_queries']:
                raise ValueError('wrong SIFT queries')
            (tmp/'test.f32le').write_bytes(subset)
        for run in range(3 if mode == 'repeat' else 1):
            for i, seed in enumerate(SEEDS):
                datasets = ['uniform'] if mode == 'holdout' else ['sift','uniform'][::(-1)**(i+run)]
                for data in datasets:
                    stem = out/f'{data}-{seed}-{run}'
                    env = {k:v for k,v in os.environ.items() if not k.startswith('HNSW_BATCH_') and k != 'WORK_ONLY'}
                    budgets = grid[::(-1)**(i+run)]
                    env.update(HNSW_BATCH_PACKED='1', EF_GRID=','.join(map(str,budgets)),
                               HNSW_BATCH_INSERTION_SEED=str(seed))
                    if data == 'sift':
                        env['HNSW_BATCH_INPUT_DIR'] = directory
                    else:
                        env['HNSW_BATCH_QUERY_SEED'] = '20261216' if mode == 'holdout' else '20261214'
                    if mode == 'work':
                        env['WORK_ONLY'] = '1'
                    first = (i+run) % 4
                    print(stem, flush=True)
                    before = resource.getrusage(resource.RUSAGE_CHILDREN)
                    start = time.monotonic()
                    proc = subprocess.run([binary,'100000','128',str(q),'128','2','42',str(first),'10'],
                                          capture_output=True, text=True, env=env)
                    elapsed = time.monotonic()-start
                    after = resource.getrusage(resource.RUSAGE_CHILDREN)
                    cpu = after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
                    order, _, log = proc.stderr.partition('\n')
                    key = digest(order.encode())
                    stem.with_suffix('.log').write_text(f'{key}\nseconds_monotonic={elapsed:.3f},cpu={cpu:.3f}\n'+log)
                    proc.check_returncode()
                    if key != (SCREEN/f'{data}-{seed}.log').read_text().splitlines()[0]:
                        raise ValueError('insertion order changed')
                    lines = proc.stdout.splitlines()
                    if mode == 'work':
                        lines.insert(0, HEADER)
                    else:
                        lines = lines[:1]+[s for s in lines[1:] if not s.startswith('BATCH,variant,')]
                    rows = list(csv.DictReader(lines))
                    if mode == 'work':
                        if [int(r['ef']) for r in rows] != budgets or log.count('PACKED_VERIFIED,') != len(grid):
                            raise ValueError('incomplete work grid')
                    else:
                        validate(rows, log, budgets, q, 2, first)
                    if mode != 'holdout':
                        old = {r['ef_search']:float(r['recall']) for r in csv.DictReader(
                            (SCREEN/f'{data}-{seed}.csv').read_text().splitlines())}
                        for r in rows:
                            ef, recall = ((r['ef'],int(r['hits'])/(q*10)) if mode=='work'
                                          else (r['ef_search'],float(r['recall'])))
                            if old[ef] != recall:
                                raise ValueError('recall changed')
                    stem.with_suffix('.csv').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    collect(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
