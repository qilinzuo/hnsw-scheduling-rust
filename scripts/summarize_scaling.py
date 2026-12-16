"""Replay the 14-arm runs and compute within-graph comparisons."""
import csv
from pathlib import Path
from statistics import mean, median
import sys

from packed_factorial import DATA, SEEDS
from scaling_checks import ARMS, BATCHES, KERNELS
from summarize_factorial import replay


def contrasts(t):
    pairs = [('Copy16Mix','B16Mix'),('B32Mix','Copy16Mix')]
    for kernel in KERNELS:
        pairs.extend((f'B{2*b}{kernel}',f'B{b}{kernel}') for b in BATCHES[:-1])
    for b in BATCHES:
        pairs.extend((f'B{b}Mix',f'B{b}{k}') for k in ('W2','W4'))
        pairs.append((f'B{b}Mix','Original'))
    return {a+'/'+b:100*(t[a]/t[b]-1) for a,b in pairs}


def analyze(block):
    passes = [{r['variant']:float(r['batch_us_per_query']) for r in block
               if int(r['pass'])==i} for i in (0,1)]
    times = {a:mean(p[a] for p in passes) for a in ARMS}
    measures = {a+'_us':v for a,v in times.items()}
    measures['wide_pct'] = 100*int(block[0]['wide'])/int(block[0]['n'])
    for r in block[:len(ARMS)]:
        a = r['variant']
        if a.startswith('B') and a.endswith('Mix'):
            s,p,q = int(r['singles']),2*int(r['pairs']),4*int(r['quads'])
            total = s+p+q
            if not total:
                raise ValueError('no neighbor distances')
            measures[a+'_quad_pct'] = 100*q/total
            measures[a+'_pair_pct'] = 100*p/total
            measures[a+'_single_pct'] = 100*s/total
            measures['distances_per_query'] = total/int(r['q'])
    return measures,contrasts(times),[contrasts(p) for p in passes]


def summarize(root,datasets=DATA,degrees=(16,32)):
    summary, effects = [], []
    for degree in degrees:
        for data in datasets:
            groups = replay(root/f'm{degree}',data,degree=degree)
            for (ef,q),blocks in sorted(groups.items()):
                recall = [float(b[0]['recall']) for b in blocks]
                key = dict(m=degree,data=data,ef=ef,q=q,eligible=int(min(recall)>=.95))
                measures,changes,passes = zip(*(analyze(b) for b in blocks))
                summary.append(dict(key,min_recall=min(recall),max_recall=max(recall),
                                    **{k:round(median(m[k] for m in measures),5)
                                       for k in sorted(measures[0])}))
                for name in changes[0]:
                    v = [c[name] for c in changes]
                    effects.append(dict(key,contrast=name,median_pct=round(median(v),5),
                                        min_pct=round(min(v),5),max_pct=round(max(v),5),
                                        faster=sum(x<0 for x in v),
                                        both=sum(a[name]<0 and b[name]<0 for a,b in passes),
                                        **{f'seed{s}':round(x,5) for s,x in zip(SEEDS,v)}))
    for name,rows in [('summary',summary),('effects',effects)]:
        with (root/f'{name}.csv').open('w') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
