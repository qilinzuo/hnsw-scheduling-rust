"""Frozen SIFT pilot with an in-query budget rule and duplicate B16 control."""
import csv
import gzip
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tarfile
import tempfile
import time

from repeat_width import BASE, GRID, SEEDS
from sift100k import digest, matrix, prepare

ARMS = ['Original','B4','B16','Copy16','ByBudget']


def verify(stdout,stderr,seed,order,first):
    ids,_,log = stderr.partition('\n')
    if digest(ids.encode()) != (BASE/f'{seed}.log').read_text().splitlines()[0]:
        raise ValueError('insertion mismatch')
    parts = log.split('EF,')[1:]
    lines = stdout.splitlines()
    rows = list(csv.DictReader(lines[:1]+[r for r in lines[1:] if not r.startswith('BATCH,variant,')]))
    if sorted(order)!=GRID or len(parts)!=4 or len(rows)!=20:
        raise ValueError('incomplete run')
    for j,ef in enumerate(order):
        checks = parts[j].splitlines()
        if len(checks)!=8 or int(checks[0])!=ef or not checks[1].startswith('PACKED_VERIFIED,'):
            raise ValueError('graph verification missing')
        calls = []
        for i,line in enumerate(checks[3:]):
            tag,budget,index,single,pair = line.split(',')
            if (tag,int(budget),int(index))!=('WIDTH',ef,i):
                raise ValueError('counter label')
            calls.append((int(single),int(pair)))
        if (calls[0]!=(0,0) or calls[2]!=calls[3] or calls[4]!=calls[1 if ef<4096 else 2]
                or len({s+2*p for s,p in calls[1:]})!=1):
            raise ValueError('counter mismatch')
        for k,r in enumerate(rows[j*5:j*5+5]):
            us = float(r['batch_us_per_query'])
            if (r['variant']!=ARMS[(first+j+k)%5] or checks[2]!=f"BATCH_VERIFIED,100,{r['recall']}"
                    or [int(r[x]) for x in ['n','dimension','ef_search','queries','repeats','top_k']]
                    != [100000,128,ef,200,2,10] or not 0<=float(r['recall'])<=1
                    or not math.isfinite(us) or us<=0):
                raise ValueError('invalid observation')
    return rows


def run(binary,archive,out):
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        prepare(archive,tmp)
        with tarfile.open(archive,'r:gz') as tar:
            query = matrix(tar.extractfile('sift/sift_query.fvecs').read(),range(2100,2200))
        (tmp/'test.f32le').write_bytes(query)
        data = digest((tmp/'data.f32le').read_bytes())
        if data!=json.loads((BASE.parents[2]/'sift100k/metadata.json').read_text())['data']:
            raise ValueError('unexpected base')
        meta = dict(binary=digest(binary.read_bytes()),data=data,query=digest(query),ids=[2100,2200],
                    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    runner=digest(Path(__file__).read_bytes()),grid=GRID,threshold=4096)
        (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
        env = {k:v for k,v in os.environ.items() if not k.startswith('HNSW_BATCH_')}
        env.update(HNSW_BATCH_PACKED='1',HNSW_BATCH_INPUT_DIR=folder)
        for run_id in range(5):
            for i,seed in enumerate(SEEDS):
                stem = out/f's{seed}-r{run_id}'
                order = [GRID,GRID[::-1],GRID[2:]+GRID[:2]][i]
                first = (i+run_id)%5
                env.update(EF_GRID=','.join(f'{ef}@0:100' for ef in order),HNSW_BATCH_INSERTION_SEED=str(seed))
                print(stem,flush=True)
                start = time.monotonic()
                before = resource.getrusage(resource.RUSAGE_CHILDREN)
                proc = subprocess.run([binary,'100000','128','100','128','2','42',str(first),'10'],
                                      text=True,capture_output=True,env=env)
                after = resource.getrusage(resource.RUSAGE_CHILDREN)
                elapsed = time.monotonic()-start
                cpu = after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
                stem.with_suffix('.stdout').write_text(proc.stdout)
                stem.with_suffix('.stderr.gz').write_bytes(gzip.compress(proc.stderr.encode(),mtime=0))
                proc.check_returncode()
                verify(proc.stdout,proc.stderr,seed,order,first)
                with (out/'runs.csv').open('a') as f:
                    if f.tell()==0:
                        f.write('seed,run,first,grid,elapsed,cpu\n')
                    f.write(f"{seed},{run_id},{first},{'-'.join(map(str,order))},{elapsed:.3f},{cpu:.3f}\n")


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
