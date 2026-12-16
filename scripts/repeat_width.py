"""Serial width repeats with historical graph-order, work and quality checks."""
import csv
import gzip
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

from batch_width import ARMS
from utilization import ROOT, SEEDS, digest, prepare_data

GRID = [128, 256, 4096, 16384]
BASE = ROOT/'utilization/width/sift'


def verify(stdout, stderr, seed, order, first):
    ref = {(int(r['ef_search']), r['variant']):r for r in
           csv.DictReader((BASE/f'{seed}.csv').read_text().splitlines())}
    ids, _, log = stderr.partition('\n')
    if digest(ids.encode()) != (BASE/f'{seed}.log').read_text().splitlines()[0]:
        raise ValueError('insertion order changed')
    chunks = log.split('EF,')[1:]
    lines = stdout.splitlines()
    rows = list(csv.DictReader(lines[:1]+[s for s in lines[1:] if not s.startswith('BATCH,variant,')]))
    if len(rows)!=4*len(order) or len(chunks)!=len(order):
        raise ValueError('incomplete grid')
    for j,ef in enumerate(order):
        checks = chunks[j].splitlines()
        if int(checks[0])!=ef or not checks[1].startswith('PACKED_VERIFIED,') or len(checks)!=7:
            raise ValueError('graph verification missing')
        for k,r in enumerate(rows[j*4:j*4+4]):
            arm = (first+j+k)%4
            old = ref[ef,ARMS[arm]]
            if any(r[key]!=old[key] for key in ('variant','n','dimension','queries','ef_search','repeats','recall','top_k')):
                raise ValueError('workload changed')
            if checks[2]!=f"BATCH_VERIFIED,100,{old['recall']}" or checks[3+arm]!=f"WIDTH,{ef},{arm},{old['singles']},{old['pairs']}":
                raise ValueError('recall or kernel calls changed')
            us = float(r['batch_us_per_query'])
            if not math.isfinite(us) or us<=0:
                raise ValueError('bad time')
    return rows


def run(binary, archive, out):
    sha = digest(binary.read_bytes())
    if sha!=json.loads((BASE/'metadata.json').read_text())['binary']:
        raise ValueError('requires archived width binary')
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        prepare_data('sift',tmp,archive)
        meta = dict(binary=sha,grid=GRID,source='4fc9b30 + packed.patch + grid.patch + width.patch (3ed7918 base)',
                    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    runner=digest(Path(__file__).read_bytes()),inputs={p.name:digest(p.read_bytes()) for p in tmp.iterdir()})
        (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
        env = {k:v for k,v in os.environ.items() if not k.startswith('HNSW_BATCH_')}
        env.update(HNSW_BATCH_INPUT_DIR=folder,HNSW_BATCH_PACKED='1')
        for run in range(3):
            for i,seed in enumerate(SEEDS):
                stem = out/f's{seed}-r{run}'
                order = [GRID,GRID[::-1],GRID[2:]+GRID[:2]][(i+run)%3]
                first = (i+2*run)%4
                env.update(EF_GRID=','.join(f'{ef}@0:100' for ef in order),HNSW_BATCH_INSERTION_SEED=str(seed))
                print(stem,flush=True)
                before = resource.getrusage(resource.RUSAGE_CHILDREN)
                start = time.monotonic()
                proc = subprocess.run([binary,'100000','128','100','128','2','42',str(first),'10'],
                                      text=True,capture_output=True,env=env)
                elapsed = time.monotonic()-start
                after = resource.getrusage(resource.RUSAGE_CHILDREN)
                cpu = after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
                stem.with_suffix('.stdout').write_text(proc.stdout)
                stem.with_suffix('.stderr.gz').write_bytes(gzip.compress(proc.stderr.encode(),mtime=0))
                proc.check_returncode()
                verify(proc.stdout,proc.stderr,seed,order,first)
                with (out/'runs.csv').open('a') as f:
                    if f.tell()==0:
                        f.write('seed,run,first,grid,elapsed,cpu\n')
                    f.write(f"{seed},{run},{first},{'-'.join(map(str,order))},{elapsed:.3f},{cpu:.3f}\n")


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
