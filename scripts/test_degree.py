import unittest
from degree_checks import check_degree


class Degree(unittest.TestCase):
    def test_merge_and_controls(self):
        a,b = (2,1,1),(0,0,2)
        calls = [(0,0,0),a,a,a]+[b]*7+[a]
        check_degree(calls,24)
        for i in (5,8,9,10,11):
            with self.assertRaises(ValueError):
                check_degree(calls[:i]+[b if i==11 else a]+calls[i+1:],24)
        calls[1] = b
        with self.assertRaisesRegex(ValueError,'merged chunks'):
            check_degree(calls,24)

    def test_policy_effects(self):
        from degree_checks import ARMS
        from summarize_degree import analyze
        block = [dict(variant=a,batch_us_per_query=(1,5)[i] if a=='Dynamic' else
                      2 if a=='B12' else 4,singles=2,pairs=1,quads=1,n=100,wide=0,
                      **{'pass':i}) for i in (0,1) for a in ARMS[::1-2*i]]
        metrics,changes,(forward,reverse),best = analyze(block,12)
        self.assertEqual(best,12)
        self.assertEqual(metrics['matched_gap_pct'],0)
        self.assertEqual(changes['Static/B12'],100)
        self.assertEqual(changes['Dynamic/Static'],-25)
        self.assertLess(forward['Dynamic/Static'],0)
        self.assertGreater(reverse['Dynamic/Static'],0)
