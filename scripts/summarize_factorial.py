"""Replay the archived checks and summarize matched elapsed-time ratios."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import sys

from packed_factorial import ARMS, BASE, DATA, SEEDS, verify


def ratios(t):
    result = {f'{a}/Original': t[a]/t['Original'] for a in ARMS[1:7]}
    for w in (1,2,4):
        result[f'B16/B8_W{w}'] = t[f'B16W{w}']/t[f'B8W{w}']
    for a,b in [(2,1),(4,1),(4,2)]:
        name = f'W{a}/W{b}'
        for batch in ('B8','B16'):
            result[name+'_'+batch] = t[f'{batch}W{a}']/t[f'{batch}W{b}']
        result[name+'_interaction'] = result[name+'_B16']/result[name+'_B8']
    for arm in ('B16W4','B16W2','B8W1','B16W1'):
        result[arm+'/B8W2'] = t[arm]/t['B8W2']
    result['control'] = t['Copy16W2']/t['B16W2']
    return result


def replay(root, data, tail=False, split=False, degree=None, policy=False):
    folder = root/data
    grid = json.loads((BASE/data/'metadata.json').read_text())['grid']
    meta = json.loads((folder/'metadata.json').read_text())
    if grid != meta['grid'] or (degree and meta['m']!=degree):
        raise ValueError('grid')
    groups = defaultdict(list)
    for i,seed in enumerate(SEEDS):
        order = [grid,grid[::-1],grid[2:]+grid[:2]][i]
        raw = (folder/f'{seed}.stdout').read_text()
        log = gzip.decompress((folder/f'{seed}.stderr.gz').read_bytes()).decode()
        rows = verify(raw,log,data,seed,order,i*3,meta['n'],tail=tail,split=split,degree=degree,policy=policy)
        with (folder/f'{seed}.csv').open() as f:
            if list(csv.DictReader(f)) != [{k:str(v) for k,v in r.items()} for r in rows]:
                raise ValueError('raw and derived records differ')
        stride = len(rows)//len(order)
        for j,(ef,lo,hi) in enumerate(order):
            groups[ef,hi-lo].append(rows[j*stride:(j+1)*stride])
    return groups


def summarize(root, datasets):
    summary, effects = [], []
    for data in datasets:
        for (ef,q), blocks in sorted(replay(root,data).items()):
            recall = [float(block[0]['recall']) for block in blocks]
            key = dict(data=data,ef=ef,q=q,eligible=int(min(recall)>=.95))
            row = dict(key,min_recall=min(recall),max_recall=max(recall))
            measures = defaultdict(list)
            changes = defaultdict(list)
            for block in blocks:
                times = {}
                for arm in ARMS:
                    records = [r for r in block if r['variant']==arm]
                    times[arm] = mean(float(r['batch_us_per_query']) for r in records)
                    measures[arm+'_us'].append(times[arm])
                    if arm.endswith(('W2','W4')) and arm!='Copy16W2':
                        r = records[0]
                        multi = 2*int(r['pairs'])+4*int(r['quads'])
                        measures[arm+'_pct'].append(100*multi/(multi+int(r['singles'])))
                for name,ratio in ratios(times).items():
                    changes[name].append(100*(ratio-1))
            row.update({k:round(median(v),5) for k,v in measures.items()})
            summary.append(row)
            for name,v in changes.items():
                effects.append(dict(key,contrast=name,median_pct=round(median(v),5),
                                    min_pct=round(min(v),5),max_pct=round(max(v),5),
                                    negative=sum(x<0 for x in v),
                                    **{f'seed{s}':round(x,5) for s,x in zip(SEEDS,v)}))
    for name,rows in [('summary',summary),('effects',effects)]:
        with (root/f'{name}.csv').open('w') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    summarize(Path(sys.argv[1]),DATA)
