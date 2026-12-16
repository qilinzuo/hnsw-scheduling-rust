"""Fixed SIFT1M grid on the original uninstrumented four-arm benchmark."""
import csv
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tarfile
import tempfile
import time

from ef100k import validate
from sift100k import ARCHIVE, digest, matrix

GRID = [128, 256, 512, 4096, 16384]


def prepare_full(archive, tmp, query_ids=range(100, 200)):
    if digest(archive.read_bytes()) != ARCHIVE:
        raise ValueError('archive hash mismatch')
    with tarfile.open(archive, 'r:gz') as tar:
        for name, size, ids, target in [('base', 1000000, range(1000000), 'data'),
                                        ('query', 10000, query_ids, 'test')]:
            entry = tar.getmember(f'sift/sift_{name}.fvecs')
            if not entry.isfile() or entry.size != size*516:
                raise ValueError(name)
            with tar.extractfile(entry) as src, (tmp/f'{target}.f32le').open('wb') as dest:
                dest.write(struct.pack('<QQ', len(ids), 128))
                src.read(ids.start*516)
                for start in range(0, len(ids), 10000):
                    count = min(10000, len(ids)-start)
                    dest.write(matrix(src.read(count*516), range(count))[16:])


def main(binary, archive, out, holdout=False):
    ids = range(1100,2100) if holdout else range(100,200)
    repeats = 10 if holdout else 2
    budgets = [256] if holdout else GRID
    previous = json.loads(Path('docs/experiments/ef100k/screen/metadata.json').read_text())
    if digest(binary.read_bytes()) != previous['binary']:
        raise ValueError('wrong control binary')
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        prepare_full(archive, tmp, ids)
        test = digest((tmp/'test.f32le').read_bytes())
        if not holdout and test != previous['sift_queries']:
            raise ValueError('query mismatch')
        meta = dict(binary=previous['binary'], archive=ARCHIVE, queries=test,
                    data=digest((tmp/'data.f32le').read_bytes()), grid=budgets,
                    query_start=ids.start, query_count=len(ids), repeats=repeats)
        if holdout:
            source = Path('docs/experiments/sift1m/metadata.json')
            if meta['data'] != json.loads(source.read_text())['data']:
                raise ValueError('base matrix mismatch')
        (out/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
        for i, seed in enumerate([11,22,33]):
            grid = [budgets, budgets[::-1], budgets[2:]+budgets[:2]][i]
            env = {k:v for k,v in os.environ.items() if not k.startswith('HNSW_BATCH_')}
            env.update(HNSW_BATCH_INPUT_DIR=folder, HNSW_BATCH_INSERTION_SEED=str(seed),
                       HNSW_BATCH_PACKED='1', EF_GRID=','.join(map(str,grid)))
            stem = out/f's{seed}'
            print('start', seed, flush=True)
            start = time.monotonic()
            proc = subprocess.run([binary,'1000000','128',str(len(ids)),'128',str(repeats),'42',str(i),'10'],
                                  capture_output=True, text=True, env=env)
            elapsed = time.monotonic()-start
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            order, _, log = proc.stderr.partition('\n')
            stem.with_suffix('.log').write_text(digest(order.encode())+'\n'+log)
            proc.check_returncode()
            lines = proc.stdout.splitlines()
            lines = lines[:1]+[r for r in lines[1:] if not r.startswith('BATCH,variant,')]
            validate(list(csv.DictReader(lines)), log, grid, len(ids), repeats, i, n=1000000)
            stem.with_suffix('.csv').write_text('\n'.join(lines)+'\n')
            print('verified', seed, elapsed, flush=True)
            with (out/'resources.csv').open('a') as f:
                if not i:
                    f.write('seed,elapsed_s,cumulative_child_cpu_s,running_peak_rss_bytes_macos\n')
                f.write(f'{seed},{elapsed:.3f},{usage.ru_utime+usage.ru_stime:.3f},{usage.ru_maxrss}\n')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:4]), holdout='--holdout' in sys.argv[4:])
