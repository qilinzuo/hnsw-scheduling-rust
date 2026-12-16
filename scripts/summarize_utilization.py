"""Validate per-query histograms and compute workload and expansion-quarter medians."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median
import sys

from utilization import ROOT, SEEDS, FIELDS, reference

HIST = [f'h{i}' for i in range(9)]
DATA = ['sift','uniform','uniform-check','million']


def ratio(a,b):
    return 100*a/b if b else None


def metrics(row):
    hist = [row[k] for k in HIST]
    batches = sum(hist)
    used = sum(i*x for i,x in enumerate(hist))
    visits, pairs, singles = row['visits'], row['pairs'], row['singles']
    if (min(row.values(), default=0) < 0 or not used <= visits <= 8*batches
            or not row['tails'] <= 8*batches-visits <= 7*row['tails']
            or not 0 <= hist[0]-row['empty_full'] <= row['tails']
            or row['empty_full'] > batches-row['tails']
            or hist[8] > batches-row['tails']
            or singles != sum(hist[1::2]) or 2*pairs+singles != used
            or 2*row['extra'] > singles):
        raise ValueError('inconsistent batch counts')
    return dict(batches=batches,valid=used,visits=visits,
                valid_per_batch=used/batches if batches else None,
                slot_pct=ratio(used,8*batches),visited_pct=ratio(visits-used,visits),
                tail_pct=ratio(row['tails'],batches),empty_pct=ratio(hist[0],batches),
                full_empty_pct=ratio(row['empty_full'],batches-row['tails']),
                singleton_pct=ratio(hist[1],batches),pairs=pairs,singles=singles,
                paired_pct=ratio(2*pairs,used),scalar_pct=ratio(singles,used),
                max_gain_pp=ratio(2*row['extra'],used),
                **{k+'_pct':ratio(row[k],batches) for k in HIST})


def load(folder,seed):
    meta = json.loads((folder/'metadata.json').read_text())
    grid = meta['grid']
    expected = {(ef,lo,i,j) for ef,lo,hi in grid for i in range(hi-lo) for j in range(4)}
    totals = {}
    with (folder/f'{seed}.csv').open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS.split(','):
            raise ValueError('header')
        for r in reader:
            ef,lo,i,j = key = tuple(int(r.pop(k)) for k in ['ef','start','query','quarter'])
            if key not in expected:
                raise ValueError(key)
            expected.remove(key)
            counts = Counter({k:int(v) for k,v in r.items()})
            metrics(counts)
            for stage in [j,4]:
                totals.setdefault((ef,lo,stage),Counter()).update(counts)
    if expected:
        raise ValueError('incomplete grid')
    return totals


def results(root,data):
    folder = root/data
    grid = json.loads((folder/'metadata.json').read_text())['grid']
    trace = {seed:load(folder,seed) for seed in SEEDS}
    for ef,lo,hi in grid:
        recalls,changes = [],[]
        for seed in SEEDS:
            ref = reference(data,seed,lo)
            rows = [r for r in csv.DictReader(ref.with_suffix('.csv').read_text().splitlines())
                    if int(r['ef_search'])==ef]
            t = {r['variant']:float(r['batch_us_per_query']) for r in rows}
            recalls.append(float(rows[0]['recall']))
            changes.append(100*(t['PackedB8W2']/t['PackedOriginal']-1))
            if data in ('sift','uniform'):
                old = ROOT/f'work100k/work/{data}-{seed}-0.csv'
                work = next(r for r in csv.DictReader(old.read_text().splitlines()) if int(r['ef'])==ef)
                if int(work['bottom_visits']) != trace[seed][ef,lo,4]['visits']:
                    raise ValueError('visit count changed')
        for j in [4,0,1,2,3]:
            group = [metrics(trace[s][ef,lo,j]) for s in SEEDS]
            summary = dict(data=data,ef=ef,q=hi-lo,stage='all' if j==4 else j+1,
                           recall_min=min(recalls),historical_change_pct=median(changes) if j==4 else None)
            for col in group[0]:
                xs = [r[col] for r in group]
                summary[col] = median(xs) if None not in xs else None
            for col in ['paired_pct','empty_pct']:
                xs = [r[col] for r in group]
                summary[col+'_min'],summary[col+'_max'] = (min(xs),max(xs)) if None not in xs else (None,None)
            yield summary


def main(root, datasets):
    writer = None
    for data in datasets:
        for r in results(root,data):
            if writer is None:
                writer = csv.DictWriter(sys.stdout,fieldnames=list(r),lineterminator='\n')
                writer.writeheader()
            writer.writerow({k:round(v,5) if isinstance(v,float) else v for k,v in r.items()})


if __name__ == '__main__':
    main(Path(sys.argv[1]),sys.argv[2:] or DATA)
