"""Report per-seed paired time changes and recall ranges, without pooling rounds."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

from ef100k import ARMS, validate


def summarize(root):
    meta = json.loads((root/'metadata.json').read_text())
    budgets = meta['budgets']
    print('data,ef,min_recall,max_recall,gate,hash_batch_pct,layout_pct,packed_batch_pct,combined_pct,packed_min_pct,packed_max_pct')
    orders = {}
    for data in ['sift','uniform']:
        results = {ef:[] for ef in budgets}
        for i, seed in enumerate([11,22,33]):
            stem = root/f'{data}-{seed}'
            rows = list(csv.DictReader(stem.with_suffix('.csv').read_text().splitlines()))
            order, log = stem.with_suffix('.log').read_text().split('\n',1)
            if orders.setdefault(seed,order) != order:
                raise ValueError('different insertion order')
            grid = [budgets, budgets[::-1], budgets[2:]+budgets[:2]][i]
            validate(rows, log, grid, meta['q'], meta['repeats'], i+meta.get('rotation', 0))
            for ef in budgets:
                group = [r for r in rows if int(r['ef_search']) == ef]
                times = {r['variant']:float(r['batch_us_per_query']) for r in group}
                a,b,c,d = (times[k] for k in ARMS)
                results[ef].append((float(group[0]['recall']),b/a,c/a,d/c,d/a))
        for ef, runs in results.items():
            recall, *ratios = zip(*runs)
            passed = 'pass' if min(recall) >= .95 else 'diagnostic'
            changes = [median(r) for r in ratios]+[min(ratios[2]),max(ratios[2])]
            print(data, ef, min(recall), max(recall), passed,
                  *(f'{100*(x-1):.2f}' for x in changes), sep=',')


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
