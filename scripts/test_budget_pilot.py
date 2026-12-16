import gzip
from pathlib import Path
import unittest

from budget_pilot import GRID, verify
from budget_report import effect

ROOT = Path(__file__).resolve().parents[1]/'docs/experiments/budget-pilot/raw'


class PilotTests(unittest.TestCase):
    def test_control_and_incomplete_runs(self):
        text = (ROOT/'s11-r0.stdout').read_text()
        log = gzip.decompress((ROOT/'s11-r0.stderr.gz').read_bytes()).decode()
        self.assertEqual(len(verify(text,log,11,GRID,0)),20)
        for bad in (log.replace('WIDTH,128,4,','WIDTH,128,4,9',1),
                    log.replace('PACKED_VERIFIED','MISSING',1)):
            with self.assertRaises(ValueError):
                verify(text,bad,11,GRID,0)
        with self.assertRaises(ValueError):
            verify(text,log,11,GRID,1)

    def test_hierarchical_pairs(self):
        sample = {(s,i):{(128,'a'):s*(i+1),(128,'b'):i+1}
                  for s in [11,22,33] for i in range(5)}
        center,medians,values=effect(sample,128,'a','b')
        self.assertEqual((center,medians,len(values)),(22,[11,22,33],15))
