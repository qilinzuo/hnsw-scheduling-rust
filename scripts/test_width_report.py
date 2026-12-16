import unittest

from width_report import ARMS, GRID, SEEDS, paired, policies


class WidthReport(unittest.TestCase):
    def test_process_pairing(self):
        samples = {}
        for seed,ratios in zip(SEEDS,[[1,1,3],[1,2,2],[1,3,3]]):
            for i,x in enumerate(ratios):
                samples[seed,i] = {(128,'a'):x*(i+1),(128,'b'):i+1}
        center,groups,values = paired(samples,128,'a','b')
        self.assertEqual(center,2)
        self.assertEqual(groups,[1,2,3])
        self.assertEqual(len(values),9)

    def test_low_and_high(self):
        cost = {(ef,a):1 for ef in GRID for a in ARMS}
        cost[128,'B4W2']=0.6
        cost[256,'B8W2']=0.8
        cost[4096,'B16W2']=0.4
        score = policies(cost)
        self.assertAlmostEqual(score['B8W2-then-B16'],0.8)
        self.assertAlmostEqual(score['B4W2-then-B16'],0.75)
        self.assertAlmostEqual(score['oracle-all'],0.7)
