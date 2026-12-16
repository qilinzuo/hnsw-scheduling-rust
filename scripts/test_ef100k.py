import unittest
from ef100k import ARMS, validate


class Sweep(unittest.TestCase):
    def test_gate_and_order(self):
        rows = [dict(variant=a, n=100000, dimension=128, queries=200, repeats=2,
                     ef_search=128, top_k=10, recall='0.90', batch_us_per_query=10)
                for a in ARMS]
        log = 'EF,128\nPACKED_VERIFIED,1,2\nBATCH_VERIFIED,100,0.90\n'
        validate(rows, log, [128], 100, 2, 0)
        for bad in (rows[:-1], rows[::-1], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                validate(bad, log, [128], 100, 2, 0)
        for key, value in [('recall','0.91'),('ef_search',256),('queries',100)]:
            with self.assertRaises(ValueError):
                validate([{**rows[0],key:value}]+rows[1:], log, [128], 100, 2, 0)


if __name__ == '__main__':
    unittest.main()
