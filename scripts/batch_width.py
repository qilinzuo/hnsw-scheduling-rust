"""Time Packed Original/B4/B8/B16 at W2 and cross-check B8 against utilization traces."""
import csv
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
import tempfile
import time

from utilization import SEEDS, digest, prepare_data, reference
from summarize_utilization import DATA, load

ARMS = ['Original','B4W2','B8W2','B16W2']


def run(binary,archive,root,data):
    folder = root/'width'/data
    folder.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        grid = prepare_data(data,Path(tmp),archive)
        meta = json.loads((root/data/'metadata.json').read_text())
        meta['binary'] = digest(binary.read_bytes())
        (folder/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
        env = {k:v for k,v in os.environ.items() if not k.startswith('HNSW_BATCH_')}
        env['HNSW_BATCH_PACKED']='1'
        if meta['query_seed']:
            env['HNSW_BATCH_QUERY_SEED']=meta['query_seed']
        else:
            env['HNSW_BATCH_INPUT_DIR']=tmp
        for i,seed in enumerate(SEEDS):
            order = [grid, grid[::-1], grid[2:]+grid[:2]][i]
            env['EF_GRID']=','.join(f'{ef}@{lo}:{hi}' for ef,lo,hi in order)
            env['HNSW_BATCH_INSERTION_SEED']=str(seed)
            print('start',data,seed,flush=True)
            start = time.monotonic()
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            proc = subprocess.run([binary,str(meta['n']),'128',str(max(hi for _,_,hi in grid)),
                                   '128','2','42',str(i),'10'],env=env,text=True,capture_output=True)
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu = after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
            elapsed = time.monotonic()-start
            ids,_,log = proc.stderr.partition('\n')
            key = digest(ids.encode())
            (folder/f'{seed}.log').write_text(f'{key}\nelapsed={elapsed:.3f},cpu={cpu:.3f}\n'+log)
            proc.check_returncode()
            if key!=(root/data/f'{seed}.log').read_text().splitlines()[0]:
                raise ValueError('order changed')
            lines = proc.stdout.splitlines()
            raw = [lines[0]]+[x for x in lines[1:] if not x.startswith('BATCH,variant,')]
            rows = list(csv.DictReader(raw))
            parts = log.split('EF,')[1:]
            if len(parts)!=len(grid) or len(rows)!=4*len(grid):
                raise ValueError('missing observation')
            traces = load(root/data,seed)
            for j,(ef,lo,hi) in enumerate(order):
                ref = reference(data,seed,lo).with_suffix('.csv')
                recall = next(r['recall'] for r in csv.DictReader(ref.read_text().splitlines())
                              if int(r['ef_search'])==ef)
                checks = parts[j].splitlines()
                if (int(checks[0])!=ef or not checks[1].startswith('PACKED_VERIFIED,') or
                        checks[2]!=f'BATCH_VERIFIED,{hi-lo},{recall}' or len(checks)!=7):
                    raise ValueError('verification mismatch')
                trace = traces[ef,lo,4]
                pair_counts = []
                for k,r in enumerate(rows[j*4:j*4+4]):
                    arm = ARMS[(i+j+k)%4]
                    count = 10 if lo==100 else 2
                    if (r['variant']!=arm or r['recall']!=recall or int(r['ef_search'])!=ef
                            or int(r['queries'])!=(hi-lo)*count or int(r['repeats'])!=count
                            or int(r['n'])!=meta['n'] or not float(r['batch_us_per_query'])>0):
                        raise ValueError('timing row mismatch')
                    label,budget,index,singles,pairs = checks[3+ARMS.index(arm)].split(',')
                    if label!='WIDTH' or int(budget)!=ef or int(index)!=ARMS.index(arm):
                        raise ValueError('probe labels')
                    r.update(singles=int(singles),pairs=int(pairs),q=hi-lo)
                    if arm!='Original' and 2*int(pairs)+int(singles)!=2*trace['pairs']+trace['singles']:
                        raise ValueError('different scoring workload')
                    if arm=='B8W2' and (int(singles),int(pairs))!=(trace['singles'],trace['pairs']):
                        raise ValueError('independent B8 count mismatch')
                    pair_counts.append((int(index),int(pairs)))
                _,p4,p8,p16 = [n for _,n in sorted(pair_counts)]
                if not p4<=p8<=p16<=p8+trace['extra']:
                    raise ValueError('pairing bounds')
            with (folder/f'{seed}.csv').open('w') as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
            print('verified',data,seed,flush=True)


def summarize(root,datasets):
    print('data,ef,q,recall_min,original_us,b4_us,b8_us,b16_us,pair4_pct,pair8_pct,pair16_pct,'
          'b4_vs_b8_pct,b16_vs_b8_pct,b8_vs_original_pct,b16_vs_original_pct,'
          'b16_vs_b8_min,b16_vs_b8_max,b16_faster')
    for data in datasets:
        folder=root/'width'/data
        grid=json.loads((folder/'metadata.json').read_text())['grid']
        for ef,lo,hi in grid:
            samples,recalls=[],[]
            for seed in SEEDS:
                rows=csv.DictReader((folder/f'{seed}.csv').read_text().splitlines())
                arms={r['variant']:r for r in rows if int(r['ef_search'])==ef and int(r['q'])==hi-lo}
                a,b,c,d=[float(arms[k]['batch_us_per_query']) for k in ARMS]
                recalls.append(float(arms['Original']['recall']))
                paired=[]
                for k in ARMS[1:]:
                    n=2*int(arms[k]['pairs'])
                    paired.append(100*n/(n+int(arms[k]['singles'])))
                samples.append([a,b,c,d,*paired,*[100*(x/y-1) for x,y in [(b,c),(d,c),(c,a),(d,a)]]])
            changes=[r[8] for r in samples]
            print(data,ef,hi-lo,min(recalls),*(f'{x:.4f}' for x in
                  [*map(median,zip(*samples)),min(changes),max(changes)]),sum(v<0 for v in changes),sep=',')


if __name__=='__main__':
    if sys.argv[1]=='summary':
        summarize(Path(sys.argv[2]),sys.argv[3:] or DATA)
    else:
        run(*map(Path,sys.argv[1:4]),sys.argv[4])
