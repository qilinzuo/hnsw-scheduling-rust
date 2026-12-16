"""Run one paired SIFT/Uniform sweep per insertion order, serially."""
import csv
import json
import os
from pathlib import Path
import subprocess
import struct
import sys
import tempfile

from sift100k import ARMS, digest, prepare


def validate(rows, log, grid, q, repeats, first, n=100000):
    if len(rows) != 4*len(grid) or log.count('PACKED_VERIFIED,') != len(grid):
        raise ValueError('incomplete sweep')
    for j, ef in enumerate(grid):
        group = rows[4*j:4*j+4]
        shift = (first+j) % 4
        if [r['variant'] for r in group] != ARMS[shift:]+ARMS[:shift]:
            raise ValueError('wrong arm rotation')
        part = log.split('EF,')[j+1].splitlines()
        if part[0] != str(ef) or not part[1].startswith('PACKED_VERIFIED,'):
            raise ValueError('missing graph check')
        for r in group:
            if ([int(r[k]) for k in ('n','dimension','ef_search','queries','repeats','top_k')]
                    != [n,128,ef,q*repeats,repeats,10]
                    or part[2] != f"BATCH_VERIFIED,{q},{r['recall']}"
                    or not 0 <= float(r['recall']) <= 1 or not float(r['batch_us_per_query']) > 0):
                raise ValueError('inconsistent measurement')


def main(binary, archive, out, q, repeats, budgets):
    confirm = os.environ.get('EF_CONFIRM') == '1'
    offset = 100 if confirm else 0
    rotation = 2 if confirm else 0
    if q < 1 or q + offset > 1000 or repeats < 1 or not budgets or min(budgets) < 1 or len(set(budgets)) != len(budgets):
        raise ValueError('invalid query window, repeats or budgets')
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(q=q, repeats=repeats, budgets=budgets, binary=digest(binary.read_bytes()),
                uniform_data_seed=42, uniform_query_seed=20261215 if confirm else 20261214,
                sift_offset=offset, rotation=rotation)
    env = {k:v for k,v in os.environ.items() if not k.startswith('HNSW_BATCH_')}
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        _, test = prepare(archive, tmp)
        old = json.loads(Path('docs/experiments/sift100k/metadata.json').read_text())
        if digest(test) != old['test'] or digest((tmp/'data.f32le').read_bytes()) != old['data']:
            raise ValueError('SIFT input changed')
        subset = struct.pack('<QQ', q, 128) + test[16+offset*512:16+(offset+q)*512]
        (tmp/'test.f32le').write_bytes(subset)
        meta['sift_queries'] = digest(subset)
        (out/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
        for i, seed in enumerate([11,22,33]):
            grid = [budgets, budgets[::-1], budgets[2:]+budgets[:2]][i]
            env.update(EF_GRID=','.join(map(str,grid)), HNSW_BATCH_PACKED='1',
                       HNSW_BATCH_INSERTION_SEED=str(seed))
            for data in ['sift','uniform'][::(-1)**i]:
                inputs = ({'HNSW_BATCH_INPUT_DIR':directory} if data == 'sift'
                          else {'HNSW_BATCH_QUERY_SEED':str(meta['uniform_query_seed'])})
                stem = out/f'{data}-{seed}'
                print(stem, 'start', flush=True)
                proc = subprocess.run([binary, '100000','128',str(q),'128',str(repeats),
                                       '42',str((i+rotation)%4),'10'], env={**env, **inputs},
                                      capture_output=True, text=True)
                order, _, log = proc.stderr.partition('\n')
                stem.with_suffix('.log').write_text(digest(order.encode())+'\n'+log)
                proc.check_returncode()
                lines = proc.stdout.splitlines()
                raw = '\n'.join([lines[0]]+[x for x in lines if not x.startswith('BATCH,variant,')])+'\n'
                validate(list(csv.DictReader(raw.splitlines())), log, grid, q, repeats, i+rotation)
                stem.with_suffix('.csv').write_text(raw)
                print(stem, 'verified', flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), int(sys.argv[4]), int(sys.argv[5]), list(map(int,sys.argv[6:])))
