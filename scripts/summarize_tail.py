"""Within-process contrasts for paired tails. Percent changes use elapsed time."""
import csv
from pathlib import Path
from statistics import mean, median
import sys

from packed_factorial import DATA, SEEDS, TAIL_ARMS, SPLIT_ARMS
from summarize_factorial import replay


def contrasts(times, split=False):
    pairs = [('B8Mix','B8W4'),('B16Mix','B16W4'),('B8Mix','B8W2'),
             ('B16Mix','B16W2'),('B16Mix','B8Mix'),('B16Mix','Original'),
             ('B16Mix','B8W2'),('B8Mix','B16W4'),('Copy16W2','B16W2')]
    if split:
        pairs = [('B16Mix',b) for b in ('Only2','Only3','B16W4','B16W2','Original')]
        pairs += [('Only2','B16W4'),('Only3','B16W4'),('Only3','Only2'),('Copy16W2','B16W2')]
    return {a+'/'+b:100*(times[a]/times[b]-1) for a,b in pairs}


def analyze(block, split=False):
    arms = SPLIT_ARMS if split else TAIL_ARMS
    passes = [{r['variant']:float(r['batch_us_per_query']) for r in block
               if int(r['pass'])==i} for i in (0,1)]
    avg = {a:mean(p[a] for p in passes) for a in arms}
    measures = {a+'_us':v for a,v in avg.items()}
    for r in block[:8]:
        if r['variant'].endswith('Mix'):
            paired = 2*int(r['pairs'])
            total = int(r['singles'])+paired+4*int(r['quads'])
            measures[r['variant']+'_converted_pct'] = 100*paired/total
    if split:
        counts = {r['variant']:int(r['pairs']) for r in block[:8]}
        total = counts['B16Mix']
        if not total:
            raise ValueError('no paired tails to partition')
        measures['only2_pair_share_pct'] = 100*counts['Only2']/total
    return measures, contrasts(avg,split), [contrasts(p,split) for p in passes]


def summarize(root, datasets, split=False):
    summary, effects = [], []
    for data in datasets:
        for (ef,q), blocks in sorted(replay(root,data,tail=not split,split=split).items()):
            recalls = [float(block[0]['recall']) for block in blocks]
            key = dict(data=data,ef=ef,q=q,eligible=int(min(recalls)>=.95))
            measures, changes, passes = zip(*(analyze(b,split) for b in blocks))
            summary.append(dict(key,min_recall=min(recalls),max_recall=max(recalls),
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
    split = sys.argv[1:2] == ['--split']
    summarize(Path(sys.argv[2 if split else 1]),DATA,split)
