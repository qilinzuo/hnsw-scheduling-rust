"""Summarize verified counts and same-process time ratios without pooling queries."""
import csv
import json
from statistics import median
import sys
from pathlib import Path

from work100k import HEADER, SEEDS, select_budget
from sift100k import ARMS


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def counts(root):
    fields = HEADER.split(',')[3:]
    print('data,ef,'+','.join(fields)+',heap_ops_per_distance,sort_items_per_distance')
    for data in ('sift','uniform'):
        groups = {}
        for seed in SEEDS:
            for r in read(root/'work'/f'{data}-{seed}-0.csv'):
                q = int(r['q'])
                vals = [int(r[k]) for k in fields]
                dist, _, pushes, pops, added, evicted, items, expanded = vals
                if not (q == 100 and added == pushes and added-evicted == items
                        and expanded <= pops <= pushes and items == q*int(r['ef'])):
                    raise ValueError(r)
                groups.setdefault(int(r['ef']), []).append([x/q for x in vals]+[
                    (pushes+pops+added+evicted)/dist, items/dist])
        if sorted(groups) != json.loads((root/'work/plan.json').read_text())['grid']:
            raise ValueError('missing ef')
        for ef, runs in sorted(groups.items()):
            if len(runs) != 3:
                raise ValueError(ef)
            print(data,ef,*(f'{median(xs):.4f}' for xs in zip(*runs)),sep=',')


def timing(root, mode):
    holdout = mode == 'holdout'
    print('data,ef,recall_min,recall_max,hash_batch_pct,layout_pct,packed_batch_pct,combined_pct,'
          'seed11_pct,seed22_pct,seed33_pct,packed_faster,n,packed_min_pct,packed_max_pct')
    for data in (['uniform'] if holdout else ['sift','uniform']):
        for ef in ([select_budget(root/'calibration')] if holdout else [4096,16384]):
            recalls, changes, groups = [], [], []
            for seed in SEEDS:
                ratios = []
                for run in range(1 if holdout else 3):
                    rows = [r for r in read(root/mode/f'{data}-{seed}-{run}.csv') if int(r['ef_search']) == ef]
                    times = {r['variant']:float(r['batch_us_per_query']) for r in rows}
                    a,b,c,d = (times[key] for key in ARMS)
                    recalls.append(float(rows[0]['recall']))
                    ratios.append([100*(x/y-1) for x,y in [(b,a),(c,a),(d,c),(d,a)]])
                    changes.append(ratios[-1][2])
                groups.append(list(map(median, zip(*ratios))))
            estimates = list(map(median,zip(*groups)))+[g[2] for g in groups]
            print(data,ef,min(recalls),max(recalls),*(f'{x:.2f}' for x in estimates),
                  sum(x<0 for x in changes),len(changes),round(min(changes),2),round(max(changes),2),sep=',')


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    if sys.argv[2] == 'work':
        counts(folder)
    else:
        timing(folder, sys.argv[2])
