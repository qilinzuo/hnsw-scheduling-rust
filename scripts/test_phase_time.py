import unittest

from ef100k import validate as check_batch
from phase_time import ARMS, FIELDS, validate


class TimingTests(unittest.TestCase):
    def test_million_shape(self):
        rows = [dict(variant=a, n=1000000, dimension=128, ef_search=128, queries=200,
                     repeats=2, top_k=10, batch_us_per_query=70, recall='0.95') for a in ARMS]
        log = 'EF,128\nPACKED_VERIFIED,100,1000\nBATCH_VERIFIED,100,0.95\n'
        check_batch(rows, log, [128], 100, 2, 0, 1000000)
        with self.assertRaises(ValueError):
            check_batch(rows, log, [128], 100, 2, 0)

    def test_phase_grid(self):
        ref = [dict(variant=a,ef_search='128',recall='0.97') for a in ARMS]
        rows = []
        for a in ARMS:
            for mode in range(3):
                r = dict.fromkeys(FIELDS.split(','),'0')
                r.update(ef='128',variant=a,mode=str(mode),count='200',recall='0.97',
                         total='100',bottom='80' if mode else '0',nscore='1' if mode==2 else '0')
                rows.append(r)
        validate(rows,ref,[128])
        for bad in (rows[:-1],rows+rows[:1]):
            with self.assertRaises(ValueError):
                validate(bad,ref,[128])
        for k,v in [('recall','0.96'),('score','90'),('npush','2'),('sort','101')]:
            with self.assertRaises(ValueError):
                validate(rows[:-1]+[{**rows[-1],k:v}],ref,[128])
