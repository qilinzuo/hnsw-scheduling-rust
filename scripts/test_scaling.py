import unittest
from collections import Counter

from scaling_checks import check_scaling


class Scaling(unittest.TestCase):
    def test_cap_and_merges(self):
        small = [(2,3,0),(4,0,1),(2,1,1)]
        large = [(0,4,0),(0,0,2),(0,0,2)]
        calls = [(0,0,0)]+small*3+large+[small[2]]
        prior = {f'B{b}W2':dict(singles=2,pairs=3) for b in (4,8,16)}
        trace = Counter(h3=1,h5=1)
        check_scaling(calls,32,trace,prior)
        with self.assertRaisesRegex(ValueError,'M16'):
            check_scaling(calls,16,trace,prior)
        calls[10:13] = small
        check_scaling(calls,16,trace,prior)
        calls[1:4] = large
        with self.assertRaisesRegex(ValueError,'lost full groups'):
            check_scaling(calls,32,trace,prior)

    def test_mirrored_comparison(self):
        from scaling_checks import ARMS
        from summarize_scaling import analyze
        block = [dict(variant=a,batch_us_per_query=(1,5)[i] if a=='B32Mix' else 4,
                      singles=2,pairs=1,quads=1,n=100,wide=25,q=2,**{'pass':i})
                 for i in (0,1) for a in ARMS[::1-2*i]]
        metrics,changes,(forward,reverse) = analyze(block)
        self.assertEqual(metrics['B32Mix_quad_pct'],50)
        self.assertEqual(metrics['distances_per_query'],4)
        self.assertEqual(changes['B32Mix/B16Mix'],-25)
        self.assertLess(forward['B32Mix/B16Mix'],0)
        self.assertGreater(reverse['B32Mix/B16Mix'],0)
        self.assertEqual(changes['B32Mix/Copy16Mix'],-25)
