"""Check the complete SIFT 100K matrix and summarize paired changes."""
import csv
from pathlib import Path
import random
from statistics import median, quantiles
import sys

from sift100k import ARMS


def interval(groups):
    rng = random.Random(42)
    estimates = []
    for _ in range(10000):
        sample = rng.choices(groups, k=len(groups))
        estimates.append(median(median(rng.choices(g, k=len(g))) for g in sample))
    estimates.sort()
    return estimates[249], estimates[9749]


def summarize(root):
    grid = csv.DictReader((root/'calibration.csv').read_text().splitlines())
    ef = next(r['ef'] for r in grid if int(r['hits']) >= 970)
    seeds = [11, 22, 33]
    runs = {}
    for i, seed in enumerate(seeds):
        group = []
        orders, recalls = set(), set()
        for first in range(i, i+5):
            stem = root/f's{seed}-p{first}'
            log = stem.with_suffix('.log').read_text().splitlines()
            orders.add(log[0])
            rows = list(csv.DictReader(stem.with_suffix('.csv').read_text().splitlines()))
            shift = first % 4
            if [r['variant'] for r in rows] != ARMS[shift:]+ARMS[:shift]:
                raise ValueError(f'bad rotation: {stem}')
            for r in rows:
                if (r['n'], r['dimension'], r['queries'], r['ef_search'], r['repeats'], r['top_k']) != (
                        '100000', '128', '10000', ef, '10', '10'):
                    raise ValueError(f'bad workload: {stem}')
                recalls.add(float(r['recall']))
                if f"BATCH_VERIFIED,1000,{r['recall']}" not in log:
                    raise ValueError(f'bad verification: {stem}')
            group.append([float(r['batch_us_per_query']) for r in rows[-shift:]+rows[:-shift]])
        if len(orders) != 1 or len(recalls) != 1:
            raise ValueError(f'inconsistent repeats: {seed}')
        runs[seed] = group
        recall = recalls.pop()
        print(f'seed={seed} ef={ef} recall={recall:.2%}', 'pass' if recall >= .95 else 'diagnostic',
              'us/query', *(round(median(x), 2) for x in zip(*group)))
    print('contrast | seed medians (%) | median | pooled Q1 Q3 | hierarchical 95% interval')
    for a, b in [(1,0), (2,0), (3,2), (3,1), (3,0)]:
        groups = [[100*(r[a]/r[b]-1) for r in g] for g in runs.values()]
        centers = list(map(median, groups))
        q1, _, q3 = quantiles(sum(groups, []), method='inclusive')
        print(f'{ARMS[a]}/{ARMS[b]}', *(f'{x:.2f}' for x in
              [*centers, median(centers), q1, q3, *interval(groups)]))


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
