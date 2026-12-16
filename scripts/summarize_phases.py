"""Produce paired medians from raw SIFT1M or nested timer logs."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

from phase_time import ARMS, GRID, MILLION_GRID, control, validate

SEEDS = (11,22,33)


def rows(path):
    return list(csv.DictReader(path.read_text().splitlines()))


def emit(keys, groups):
    for k in keys:
        print(k,end=',')
    print(','.join(f'{median(v):.5f}' for v in zip(*groups)))


def million(root):
    print('ef,recall_min,recall_max,hash_us,hash_batch_us,packed_us,packed_batch_us,'
          'hash_batch_pct,layout_pct,packed_batch_pct,combined_pct,packed_min_pct,packed_max_pct')
    for ef in json.loads((root/'metadata.json').read_text())['grid']:
        recalls, groups = [], []
        for seed in SEEDS:
            group = [r for r in rows(root/f's{seed}.csv') if int(r['ef_search'])==ef]
            times = {r['variant']:float(r['batch_us_per_query']) for r in group}
            a,b,c,d = [times[k] for k in ARMS]
            recalls.append(float(group[0]['recall']))
            groups.append([a,b,c,d]+[100*(x-1) for x in (b/a,c/a,d/c,d/a)])
        changes = [g[6] for g in groups]
        for g in groups:
            g.extend([min(changes),max(changes)])
        emit([ef,min(recalls),max(recalls)],groups)


def phases(root, data):
    print('data,ef,arm,reference_us,off_us,coarse_us,upper_us,bottom_us,sort_us,other_us,'
          'upper_pct,bottom_pct,sort_pct,coarse_vs_off_pct,fine_vs_off_pct,empty_ns,'
          'fine_score_us,fine_pop_us,fine_push_us,fine_keep_us,'
          'adjusted_score_us,adjusted_pop_us,adjusted_push_us,adjusted_keep_us')
    grid = MILLION_GRID if data=='million' else GRID
    groups = {(ef,arm):[] for ef in grid for arm in ARMS}
    for seed in ([11] if data=='million' else SEEDS):
        stem = root/f'{data}-{seed}'
        raw = rows(stem.with_suffix('.csv'))
        ref = rows(control(data,seed).with_suffix('.csv'))
        validate(raw,ref,grid)
        empty = {}
        for line in stem.with_suffix('.log').read_text().splitlines():
            if line.startswith('EMPTY,'):
                _,ef,ns,count = line.split(',')
                empty[int(ef)] = int(ns)/int(count)
        for (ef,arm), samples in groups.items():
            def matches(r, key):
                return int(r[key])==ef and r['variant']==arm
            base = next(float(r['batch_us_per_query']) for r in ref if matches(r,'ef_search'))
            off,coarse,fine = sorted([r for r in raw if matches(r,'ef')],key=lambda r:r['mode'])
            divisor = int(off['count'])*1000
            t0,t1,t2 = [int(r['total'])/divisor for r in (off,coarse,fine)]
            parts = [int(coarse[k])/divisor for k in ['upper','bottom','sort']]
            names = ['score','pop','push','keep']
            detailed = [int(fine[k])/divisor for k in names]
            adjusted = [(int(fine[k])-empty[ef]*int(fine['n'+k]))/divisor for k in names]
            samples.append([base,t0,t1,*parts,t1-sum(parts),*[100*x/t1 for x in parts],
                            100*(t1/t0-1),100*(t2/t0-1),empty[ef],*detailed,*adjusted])
    for (ef,arm), samples in groups.items():
        emit([data,ef,arm],samples)


if __name__ == '__main__':
    if len(sys.argv)==2:
        million(Path(sys.argv[1]))
    else:
        phases(Path(sys.argv[1]),sys.argv[2])
