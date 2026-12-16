"""Revalidate every raw pilot process and report paired effects and control spread."""
import csv
import gzip
from pathlib import Path
from statistics import mean,median
import sys

from budget_pilot import ARMS, GRID, SEEDS, verify


def read(raw):
    samples,recalls = {},{}
    with (raw/'runs.csv').open() as f:
        for run in csv.DictReader(f):
            seed,i,first = (int(run[x]) for x in ['seed','run','first'])
            order = list(map(int,run['grid'].split('-')))
            if (seed,i) in samples or first!=(SEEDS.index(seed)+i)%5:
                raise ValueError('rotation mismatch')
            stem = raw/f's{seed}-r{i}'
            rows = verify(stem.with_suffix('.stdout').read_text(),
                          gzip.decompress(stem.with_suffix('.stderr.gz').read_bytes()).decode(),
                          seed,order,first)
            samples[seed,i] = {}
            for r in rows:
                ef,arm,t = int(r['ef_search']),r['variant'],float(r['batch_us_per_query'])
                recall = float(r['recall'])
                if recalls.setdefault((seed,ef),recall)!=recall:
                    raise ValueError('recall drift')
                samples[seed,i][ef,arm]=t
    if set(samples)!={(seed,i) for seed in SEEDS for i in range(5)}:
        raise ValueError('missing process')
    return samples,recalls


def effect(samples,ef,a,b):
    groups = [[samples[s,i][ef,a]/samples[s,i][ef,b] for i in range(5)] for s in SEEDS]
    centers = [median(xs) for xs in groups]
    values = sum(groups,[])
    return median(centers),centers,values


def report(root):
    samples,recalls = read(root/'raw')
    with (root/'paired.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['ef','min_recall','max_recall','arm','baseline','median_pct','seed11_pct',
                      'seed22_pct','seed33_pct','min_pct','max_pct','faster_of_15'])
        for ef in GRID:
            q = [recalls[s,ef] for s in SEEDS]
            for a,b in [(x,'Original') for x in ARMS[1:]]+[
                    ('B4','B16'),('Copy16','B16'),('ByBudget','B16'),('ByBudget','B4')]:
                group,centers,values=effect(samples,ef,a,b)
                out.writerow([ef,min(q),max(q),a,b,*[round(100*(x-1),5)
                        for x in [group,*centers,min(values),max(values)]],sum(v<1 for v in values)])
    with (root/'overall.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['arm','mean_normalized_cost','vs_fixed_B16_pct','mean_direct_vs_B16_pct'])
        base = mean(effect(samples,e,'B16','Original')[0] for e in GRID)
        for a in ARMS:
            cost = mean(effect(samples,e,a,'Original')[0] for e in GRID)
            direct = mean(effect(samples,e,a,'B16')[0] for e in GRID)
            out.writerow([a,round(cost,7),round(100*(cost/base-1),5),round(100*(direct-1),5)])


if __name__=='__main__':
    report(Path(sys.argv[1]))
