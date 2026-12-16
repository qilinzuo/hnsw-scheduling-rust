"""Paired time changes for E13-E17, grouped by graph and query slice."""
import csv
from pathlib import Path
from statistics import mean, median
import sys

from degree_checks import ARMS, BATCHES, CAPS
from packed_factorial import DATA, SEEDS
from summarize_factorial import replay


def contrasts(times, m):
    matched = f'B{m}'
    pairs = [('Static',matched),('Static','B16'),('Static','B32'),('Static','Original'),
             ('Dynamic','Static'),('Probe','Static'),('Dynamic','Probe'),
             ('Dynamic',matched),('Dynamic','B16'),('Dynamic','B32'),
             ('Dynamic','Original'),('Copy16','B16')]
    pairs.extend((matched,f'B{b}') for b in BATCHES if b!=m)
    return {a+'/'+b:100*(times[a]/times[b]-1) for a,b in pairs}


def analyze(block, m):
    passes = [{r['variant']:float(r['batch_us_per_query']) for r in block
               if int(r['pass'])==i} for i in (0,1)]
    times = {a:mean(p[a] for p in passes) for a in ARMS}
    metrics = {a+'_us':v for a,v in times.items()}
    metrics['wide_pct'] = 100*int(block[0]['wide'])/int(block[0]['n'])
    for r in block[:len(ARMS)]:
        a = r['variant']
        if a.startswith('B'):
            s,p,q = int(r['singles']),2*int(r['pairs']),4*int(r['quads'])
            if not s+p+q:
                raise ValueError('no neighbor distances')
            metrics[a+'_quad_pct'] = 100*q/(s+p+q)
            metrics[a+'_single_pct'] = 100*s/(s+p+q)
    best = min(BATCHES,key=lambda b:times[f'B{b}'])
    metrics['matched_gap_pct'] = 100*(times[f'B{m}']/times[f'B{best}']-1)
    metrics['dynamic_gap_pct'] = 100*(times['Dynamic']/times[f'B{best}']-1)
    return metrics,contrasts(times,m),[contrasts(p,m) for p in passes],best


def summarize(root,datasets=DATA,degrees=CAPS):
    summary, effects = [], []
    for m in degrees:
        for data in datasets:
            groups = replay(root/f'm{m}',data,degree=m,policy=True)
            for (ef,q),blocks in sorted(groups.items()):
                recall = [float(b[0]['recall']) for b in blocks]
                key = dict(m=m,data=data,ef=ef,q=q,eligible=int(min(recall)>=.95))
                measures,changes,passes,best = zip(*(analyze(b,m) for b in blocks))
                summary.append(dict(key,min_recall=min(recall),max_recall=max(recall),
                                    **{f'best{s}':b for s,b in zip(SEEDS,best)},
                                    **{k:round(median(r[k] for r in measures),5)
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
