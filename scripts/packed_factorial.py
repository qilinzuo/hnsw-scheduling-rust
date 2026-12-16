"""Serial Packed B x W factorial with mirrored measurement order."""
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

import degree_checks
import scaling_checks
from summarize_utilization import DATA, load
from utilization import ROOT, SEEDS, digest, prepare_data

BASE = ROOT/'utilization'
ARMS = ['Original','B8W1','B8W2','B8W4','B16W1','B16W2','B16W4','Copy16W2']


TAIL_ARMS = [name.replace('W1','Mix') for name in ARMS]


SPLIT_ARMS = ['Original','Only2','B8W2','Only3','B16Mix','B16W2','B16W4','Copy16W2']


def check_split(calls, trace, prior):
    if len(calls)!=8 or calls[0]!=(0,0,0) or calls[5]!=calls[7]:
        raise ValueError('split controls')
    total = sum(k*trace[f'h{k}'] for k in range(9))
    for s,p,q in calls[1:]:
        if min(s,p,q)<0 or s+2*p+4*q!=total:
            raise ValueError('split conservation')
    for i in (2,5):
        r = prior[SPLIT_ARMS[i]]
        if calls[i]!=(int(r['singles']),int(r['pairs']),0):
            raise ValueError('split W2 mismatch')
    if calls[6][1] or any(calls[i][2]!=calls[6][2] for i in (1,3,4)):
        raise ValueError('split quad mismatch')
    if calls[1][1]+calls[3][1]!=calls[4][1] or calls[4][0]!=calls[5][0]:
        raise ValueError('split pairs')


def check_calls(calls, trace, prior, tail=False):
    if tail:
        calls = list(calls)
        for i in (1,4):
            singles,pairs,_ = calls[i+1]
            quads = calls[i+2][2]
            if calls[i] != (singles,pairs-2*quads,quads) or pairs < 2*quads:
                raise ValueError('mixed remainder')
            # The original W1 slots now hold Mix. Check the shared controls below.
            calls[i] = (singles+2*pairs,0,0)
    if len(calls)!=8 or calls[0]!=(0,0,0) or calls[5]!=calls[7]:
        raise ValueError('control calls')
    n = sum(k*trace[f'h{k}'] for k in range(9))
    for name,(s,p,q) in zip(ARMS[1:],calls[1:]):
        if min(s,p,q)<0 or s+2*p+4*q!=n or (p and not name.endswith('W2')) or (q and not name.endswith('W4')):
            raise ValueError('kernel conservation')
    for j in [2,5]:
        r = prior[ARMS[j]]
        if calls[j]!=(int(r['singles']),int(r['pairs']),0):
            raise ValueError('historical W2 mismatch')
    if calls[3][2]!=sum((k//4)*trace[f'h{k}'] for k in range(9)):
        raise ValueError('W4 histogram mismatch')
    if not calls[3][2]<=calls[6][2]<=calls[5][1]//2:
        raise ValueError('quad bounds')


def verify(stdout, stderr, data, seed, order, first, n, tail=False, split=False, degree=None, policy=False):
    arms = SPLIT_ARMS if split else TAIL_ARMS if tail else ARMS
    if degree:
        arms = degree_checks.ARMS if policy else scaling_checks.ARMS
    size = len(arms)
    wide = None
    ids,_,log = stderr.partition('\n')
    if digest(ids.encode())!=(BASE/data/f'{seed}.log').read_text().splitlines()[0]:
        raise ValueError('insertion order')
    parts = log.split('EF,')[1:]
    lines = stdout.splitlines()
    rows = list(csv.DictReader(lines[:1]+[s for s in lines[1:] if not s.startswith('BATCH,pass,')]))
    if len(parts)!=len(order) or len(rows)!=2*size*len(order):
        raise ValueError('incomplete schedule')
    traces = load(BASE/data,seed)
    old = list(csv.DictReader((BASE/'width'/data/f'{seed}.csv').read_text().splitlines()))
    for j,(ef,lo,hi) in enumerate(order):
        q = hi-lo
        repeats = 5 if lo==100 else 1
        prior = {r['variant']:r for r in old if int(r['ef_search'])==ef and int(r['q'])==q}
        recall = prior['Original']['recall']
        checks = parts[j].splitlines()
        if degree:
            tag,_,_,m,w = checks[1].split(',')
            if tag!='PACKED_VERIFIED' or int(m)!=degree or not 0<=int(w)<=n or (degree<=16 and int(w)):
                raise ValueError('graph cap')
            if wide is not None and wide!=int(w):
                raise ValueError('changed graph')
            wide = int(w)
            if degree!=16:
                recall = checks[2].split(',')[-1]
                if not 0<=float(recall)<=1:
                    raise ValueError('recall range')
        if (len(checks)!=size+3 or int(checks[0])!=ef or not checks[1].startswith('PACKED_VERIFIED,')
                or checks[2]!=f'BATCH_VERIFIED,{q},{recall}'):
            raise ValueError('graph or recall')
        calls = []
        for k,line in enumerate(checks[3:]):
            label,budget,index,s,p,w = line.split(',')
            if (label,int(budget),int(index))!=('WIDTH',ef,k):
                raise ValueError('counter labels')
            calls.append((int(s),int(p),int(w)))
        if policy:
            degree_checks.check_degree(calls,degree)
        elif degree:
            scaling_checks.check_scaling(calls,degree,traces[ef,lo,4],prior)
        elif split:
            check_split(calls,traces[ef,lo,4],prior)
        else:
            check_calls(calls,traces[ef,lo,4],prior,tail)
        for k,r in enumerate(rows[j*2*size:(j+1)*2*size]):
            idx = (first+j+min(k,2*size-1-k))%size
            us = float(r['batch_us_per_query'])
            if (r['variant']!=arms[idx] or r['recall']!=recall or not math.isfinite(us) or us<=0
                    or [int(r[x]) for x in ['n','dimension','ef_search','queries','repeats','top_k','pass']]
                    != [n,128,ef,q*repeats,repeats,10,k//size]):
                raise ValueError('workload or order')
            if degree:
                r.update(m=degree,wide=wide)
            r.update(q=q,seed_id=seed,singles=calls[idx][0],pairs=calls[idx][1],quads=calls[idx][2])
    return rows


def run(binary, archive, root, data, tail=False, split=False, degree=None, policy=False):
    out = root/data
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        grid = prepare_data(data,tmp,archive)
        meta = json.loads((BASE/data/'metadata.json').read_text())
        meta.update(binary=digest(binary.read_bytes()),runner=digest(Path(__file__).read_bytes()),
                    inputs={p.name:digest(p.read_bytes()) for p in tmp.iterdir()},
                    source='3ed7918 + packed/grid/width/factorial' + ('/tail/scaling/degree' if policy else '/tail/scaling' if degree else '/tail/split' if split else '/tail' if tail else '') + ' patches',
                    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
        if degree:
            meta['m'] = degree
            meta['checks'] = digest(Path((degree_checks if policy else scaling_checks).__file__).read_bytes())
        (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
        env = {k:v for k,v in os.environ.items() if not k.startswith('HNSW_BATCH_')}
        env['HNSW_BATCH_PACKED']='1'
        if degree:
            env['HNSW_BATCH_M'] = str(degree)
        if meta['query_seed']:
            env['HNSW_BATCH_QUERY_SEED']=meta['query_seed']
        else:
            env['HNSW_BATCH_INPUT_DIR']=directory
        for i,seed in enumerate(SEEDS):
            order = [grid,grid[::-1],grid[2:]+grid[:2]][i]
            env.update(HNSW_BATCH_INSERTION_SEED=str(seed),
                       EF_GRID=','.join(f'{ef}@{lo}:{hi}' for ef,lo,hi in order))
            first = 3*i
            print('start',data,seed,flush=True)
            start = time.monotonic()
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            proc = subprocess.run([binary,str(meta['n']),'128',str(max(hi for _,_,hi in grid)),
                                   '128','1','42',str(first),'10'],env=env,text=True,capture_output=True)
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu = after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
            elapsed = time.monotonic()-start
            (out/f'{seed}.stdout').write_text(proc.stdout)
            (out/f'{seed}.stderr.gz').write_bytes(gzip.compress(proc.stderr.encode(),mtime=0))
            proc.check_returncode()
            rows = verify(proc.stdout,proc.stderr,data,seed,order,first,meta['n'],tail,split,degree,policy)
            with (out/f'{seed}.csv').open('w') as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
            with (out/'runs.csv').open('a') as f:
                if not f.tell():
                    f.write('seed,first,elapsed,cpu\n')
                f.write(f'{seed},{first},{elapsed:.3f},{cpu:.3f}\n')
            print('verified',data,seed,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--degree']:
        binary,archive,root = map(Path,sys.argv[2:5])
        for name in sys.argv[5:] or DATA:
            for m in (12,24,48,8,16,32):
                print('M',m,flush=True)
                run(binary,archive,root/f'm{m}',name,degree=m,policy=True)
        sys.exit()
    if sys.argv[1:2]==['--scaling']:
        binary,archive,root = map(Path,sys.argv[2:5])
        for name in sys.argv[5:] or DATA:
            for m in (16,32):
                print('M',m,flush=True)
                run(binary,archive,root/f'm{m}',name,degree=m)
        sys.exit()
    mixed = sys.argv[1:2] == ['--tail']
    split = sys.argv[1:2] == ['--split']
    args = sys.argv[2:] if mixed or split else sys.argv[1:]
    for name in args[3:] or DATA:
        run(*map(Path,args[:3]),name,tail=mixed,split=split)
