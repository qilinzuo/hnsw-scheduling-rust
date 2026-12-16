"""Collect nested stage timers and compare to matching uninstrumented rows."""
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

from sift100k import ARMS, digest, prepare
from sift_million import prepare_full

FIELDS = 'ef,variant,mode,count,recall,total,upper,bottom,sort,score,pop,push,keep,nscore,npop,npush,nkeep'
GRID = [128,4096,16384]
MILLION_GRID = [128,256,4096,16384]


def control(data, seed):
    if data == 'million':
        return Path(f'docs/experiments/sift1m/s{seed}')
    return Path(f'docs/experiments/ef100k/screen/{data}-{seed}')


def validate(rows, ref, grid):
    baseline = {(r['ef_search'], r['variant']):r for r in ref}
    expected = {(str(ef),arm,str(mode)) for ef in grid for arm in ARMS for mode in range(3)}
    for row in rows:
        key = row['ef'],row['variant'],row['mode']
        if key not in expected:
            raise ValueError(key)
        expected.remove(key)
        if row['recall'] != baseline[key[:2]]['recall'] or row['count'] != '200':
            raise ValueError('workload mismatch')
        t = {k:int(row[k]) for k in FIELDS.split(',')[5:]}
        if min(t.values()) < 0 or not t['total'] or t['upper']+t['bottom']+t['sort'] > t['total']:
            raise ValueError('invalid coarse time')
        if sum(t[k] for k in ['score','pop','push','keep']) > t['bottom']:
            raise ValueError('invalid nested time')
        if (t['bottom']>0) != (key[2]!='0') or (t['nscore']>0) != (key[2]=='2') or t['npush']!=t['nkeep']:
            raise ValueError('invalid probes')
    if expected:
        raise ValueError('missing observation')


def main(binary, archive, out, million=False):
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        if million:
            prepare_full(archive, tmp)
        else:
            _, queries = prepare(archive, tmp)
            (tmp/'test.f32le').write_bytes(struct.pack('<QQ',100,128)+queries[16:51216])
        info = dict(binary=digest(binary.read_bytes()), data=digest((tmp/'data.f32le').read_bytes()),
                    queries=digest((tmp/'test.f32le').read_bytes()))
        original = Path('docs/experiments')/('sift1m' if million else 'sift100k')/'metadata.json'
        screen = Path('docs/experiments/ef100k/screen/metadata.json')
        if (info['data'] != json.loads(original.read_text())['data'] or
                info['queries'] != json.loads(screen.read_text())['sift_queries']):
            raise ValueError('matrix mismatch')
        (out/'metadata.json').write_text(json.dumps(info,indent=2)+'\n')
        for i, seed in enumerate([11] if million else [11,22,33]):
            grid = MILLION_GRID if million else [GRID, GRID[::-1], GRID[1:]+GRID[:1]][i]
            for data in (['million'] if million else ['sift','uniform'][::(-1)**i]):
                stem = out/f'{data}-{seed}'
                ref = control(data,seed)
                env = {k:v for k,v in os.environ.items() if not k.startswith('HNSW_BATCH_') and k!='WORK_ONLY'}
                env.update(PHASES='1',EF_GRID=','.join(map(str,grid)),HNSW_BATCH_PACKED='1',
                           HNSW_BATCH_INSERTION_SEED=str(seed))
                if data == 'uniform':
                    env['HNSW_BATCH_QUERY_SEED']='20261214'
                else:
                    env['HNSW_BATCH_INPUT_DIR']=folder
                print(stem, flush=True)
                start = time.monotonic()
                before = resource.getrusage(resource.RUSAGE_CHILDREN)
                proc = subprocess.run([binary,'1000000' if million else '100000','128','100',
                                       '128','2','42',str(i),'10'], env=env, capture_output=True,text=True)
                after = resource.getrusage(resource.RUSAGE_CHILDREN)
                cpu = after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
                elapsed = time.monotonic()-start
                order,_,log = proc.stderr.partition('\n')
                key = digest(order.encode())
                stem.with_suffix('.log').write_text(f'{key}\nelapsed={elapsed:.3f},cpu={cpu:.3f}\n'+log)
                proc.check_returncode()
                if (key != ref.with_suffix('.log').read_text().splitlines()[0] or
                        log.count('PACKED_VERIFIED,')!=len(grid) or log.count('BATCH_VERIFIED,100,')!=len(grid)):
                    raise ValueError('graph or query verification missing')
                raw = FIELDS+'\n'+proc.stdout
                validate(csv.DictReader(raw.splitlines()),csv.DictReader(ref.with_suffix('.csv').read_text().splitlines()),grid)
                stem.with_suffix('.csv').write_text(raw)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:4]), million='--million' in sys.argv[4:])
