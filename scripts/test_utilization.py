from collections import Counter
import unittest

from summarize_utilization import metrics


class BatchChecks(unittest.TestCase):
    def test_partial_tail_and_scalar(self):
        # One full empty batch, one full batch with three hits and a 2-slot tail with one hit.
        row = Counter(visits=18, tails=1, empty_full=1, pairs=1, singles=2,
                      extra=1, h0=1, h1=1, h3=1)
        m = metrics(row)
        self.assertEqual(m['paired_pct'],50)
        self.assertEqual(m['full_empty_pct'],50)
        self.assertEqual(m['max_gain_pp'],50)
        self.assertAlmostEqual(m['visited_pct'],100*14/18)
        self.assertAlmostEqual(m['slot_pct'],100*4/24)
        for k,v in [('visits',24),('pairs',2),('singles',0),('extra',2),('h1',-1)]:
            with self.assertRaises(ValueError):
                metrics(Counter({**row,k:v}))

    def test_empty_and_full(self):
        self.assertIsNone(metrics(Counter())['paired_pct'])
        empty = metrics(Counter(visits=3,tails=1,h0=1))
        self.assertIsNone(empty['full_empty_pct'])
        self.assertEqual(empty['visited_pct'],100)
        self.assertEqual(metrics(Counter(visits=8,pairs=4,h8=1))['paired_pct'],100)
