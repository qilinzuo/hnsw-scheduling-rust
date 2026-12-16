"""Hierarchical medians and optimistic offline workload selection diagnostics."""
import csv
import gzip
from pathlib import Path
from statistics import mean, median
import sys

from repeat_width import ARMS, GRID, SEEDS, verify


def collect(root):
    samples = {}
    with (root/'runs.csv').open() as f:
        for run in csv.DictReader(f):
            seed, i = int(run['seed']), int(run['run'])
            stem = root/f's{seed}-r{i}'
            grid = [int(x) for x in run['grid'].split('-')]
            if sorted(grid)!=GRID or (seed,i) in samples:
                raise ValueError('duplicate or incomplete run')
            rows = verify(stem.with_suffix('.stdout').read_text(),
                          gzip.decompress(stem.with_suffix('.stderr.gz').read_bytes()).decode(),
                          seed,grid,int(run['first']))
            samples[seed,i] = {(int(r['ef_search']),r['variant']):float(r['batch_us_per_query']) for r in rows}
    if set(samples)!={(seed,i) for seed in SEEDS for i in range(3)}:
        raise ValueError('missing process')
    return samples


def paired(samples, ef, a, b):
    groups = [[samples[s,i][ef,a]/samples[s,i][ef,b] for i in range(3)] for s in SEEDS]
    centers = [median(g) for g in groups]
    values = sum(groups,[])
    return median(centers),centers,values


def policies(cost):
    fixed = {arm:mean(cost[ef,arm] for ef in GRID) for arm in ARMS}
    for low in ARMS[1:3]:
        fixed[low+'-then-B16'] = mean(cost[ef,low if ef<4096 else 'B16W2'] for ef in GRID)
    fixed['oracle-B8-B16'] = mean(min(cost[ef,a] for a in ARMS[2:]) for ef in GRID)
    fixed['oracle-all'] = mean(min(cost[ef,a] for a in ARMS) for ef in GRID)
    return fixed


def report(root):
    samples = collect(root)
    cost = {}
    with (root/'paired.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['ef','arm','baseline','median_pct','s11_pct','s22_pct','s33_pct','min_pct','max_pct','faster_of_9'])
        for ef in GRID:
            for a in ARMS:
                cost[ef,a] = paired(samples,ef,a,ARMS[0])[0]
            for a,b in [(a,ARMS[0]) for a in ARMS[1:]]+[(ARMS[3],ARMS[2]),(ARMS[3],ARMS[1]),(ARMS[1],ARMS[2])]:
                center,groups,vals = paired(samples,ef,a,b)
                out.writerow([ef,a,b,*[round(100*(x-1),5) for x in [center,*groups,min(vals),max(vals)]],sum(x<1 for x in vals)])
    scores = policies(cost)
    best = min(scores[a] for a in ARMS)
    with (root/'offline.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['policy','mean_normalized_cost','vs_best_fixed_pct'])
        for name,x in scores.items():
            out.writerow([name,round(x,7),round(100*(x/best-1),5)])


if __name__=='__main__':
    report(Path(sys.argv[1]))
