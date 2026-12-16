"""Gather logical B8W2 utilization counts from a verification-only benchmark."""
import csv
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from sift100k import digest, prepare
from sift_million import prepare_full, GRID

ROOT = Path('docs/experiments')
SEEDS = (11,22,33)
SCREEN = ROOT/'ef100k/screen'
BUDGETS = json.loads((SCREEN/'metadata.json').read_text())['budgets']
FIELDS = 'ef,start,query,quarter,visits,tails,empty_full,pairs,singles,extra,' + ','.join(f'h{i}' for i in range(9))


def reference(data, seed, start):
    if data == 'million':
        return ROOT/'sift1m'/('holdout' if start else '')/f's{seed}'
    if data == 'uniform-check':
        return ROOT/f'work100k/holdout/uniform-{seed}-0'
    return SCREEN/f'{data}-{seed}'


def check_file(path, expected):
    if digest(path.read_bytes()) != json.loads(expected.read_text())['data']:
        raise ValueError('base matrix changed')


def prepare_data(data, tmp, archive):
    if data == 'million':
        prepare_full(archive,tmp,range(100,2100))
        check_file(tmp/'data.f32le', ROOT/'sift1m/metadata.json')
        path = tmp/'test.f32le'
        raw = path.read_bytes()[16:]
        queries = raw[:51200]+raw[512000:]
        path.write_bytes(struct.pack('<QQ',1100,128)+queries)
        for part, count, meta in [(queries[:51200],100,ROOT/'sift1m/metadata.json'),
                                  (queries[51200:],1000,ROOT/'sift1m/holdout/metadata.json')]:
            if digest(struct.pack('<QQ',count,128)+part) != json.loads(meta.read_text())['queries']:
                raise ValueError('query slice changed')
        return [(ef,0,100) for ef in GRID]+[(256,100,1100)]
    if data == 'sift':
        _,test = prepare(archive,tmp)
        check_file(tmp/'data.f32le',ROOT/'sift100k/metadata.json')
        subset = struct.pack('<QQ',100,128)+test[16:51216]
        if digest(subset) != json.loads((SCREEN/'metadata.json').read_text())['sift_queries']:
            raise ValueError('query slice changed')
        (tmp/'test.f32le').write_bytes(subset)
    elif data == 'uniform-check':
        return [(12288,0,256)]
    elif data != 'uniform':
        raise ValueError(data)
    return [(ef,0,100) for ef in BUDGETS]


def run(binary, archive, out, data):
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        grid = prepare_data(data,Path(folder),archive)
        env = {k:v for k,v in os.environ.items() if not k.startswith('HNSW_BATCH_')}
        env.update(HNSW_BATCH_PACKED='1',EF_GRID=','.join(f'{ef}@{lo}:{hi}' for ef,lo,hi in grid))
        if data.startswith('uniform'):
            env['HNSW_BATCH_QUERY_SEED']='20261214' if data=='uniform' else '20261216'
        else:
            env['HNSW_BATCH_INPUT_DIR']=folder
        n = 1000000 if data=='million' else 100000
        (out/'metadata.json').write_text(json.dumps(dict(binary=digest(binary.read_bytes()),
            data=data, n=n, grid=grid, query_seed=env.get('HNSW_BATCH_QUERY_SEED')),indent=2)+'\n')
        for seed in SEEDS:
            print('start',data,seed,flush=True)
            env['HNSW_BATCH_INSERTION_SEED']=str(seed)
            proc = subprocess.run([binary,str(n),'128',str(max(hi for _,_,hi in grid)),'128','1','42','0','10'],
                                  env=env,text=True,capture_output=True)
            order,_,log = proc.stderr.partition('\n')
            key = digest(order.encode())
            (out/f'{seed}.log').write_text(key+'\n'+log)
            proc.check_returncode()
            parts = log.split('EF,')[1:]
            if len(parts)!=len(grid):
                raise ValueError('missing budget')
            for (ef,lo,hi),part in zip(grid,parts):
                ref = reference(data,seed,lo)
                expected = next(r for r in csv.DictReader(ref.with_suffix('.csv').read_text().splitlines())
                                if int(r['ef_search'])==ef)
                lines = part.splitlines()
                if (ref.with_suffix('.log').read_text().splitlines()[0]!=key or int(lines[0])!=ef
                        or not lines[1].startswith('PACKED_VERIFIED,')
                        or lines[2]!=f"BATCH_VERIFIED,{hi-lo},{expected['recall']}"):
                    raise ValueError((data,seed,ef,lo))
            if len(proc.stdout.splitlines())!=sum(4*(hi-lo) for _,lo,hi in grid):
                raise ValueError('incomplete query trace')
            (out/f'{seed}.csv').write_text(FIELDS+'\n'+proc.stdout)
            print('verified',data,seed,flush=True)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:4]), sys.argv[4])
