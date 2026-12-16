import unittest
from collections import Counter
from packed_factorial import check_calls


class Calls(unittest.TestCase):
    def test_tails(self):
        calls = [(0,0,0),(8,0,0),(2,3,0),(4,0,1),(8,0,0),(0,4,0),(0,0,2),(0,4,0)]
        trace = Counter(h3=1,h5=1)
        prior = dict(B8W2=dict(singles=2,pairs=3),B16W2=dict(singles=0,pairs=4))
        check_calls(calls,trace,prior)
        for index,invalid in [(3,(0,0,2)),(7,(2,3,0)),(6,(0,2,1)),(1,(7,0,0))]:
            with self.assertRaises(ValueError):
                check_calls(calls[:index]+[invalid]+calls[index+1:],trace,prior)


class Interaction(unittest.TestCase):
    def test_multiplicative(self):
        from summarize_factorial import ratios
        times = dict(Original=12,B8W1=8,B8W2=4,B8W4=2,B16W1=4,B16W2=2,B16W4=1,Copy16W2=2)
        self.assertEqual(ratios(times)['W4/W2_interaction'],1)
        self.assertEqual(ratios(times)['control'],1)
        times['B16W4'] = 0.75
        self.assertEqual(ratios(times)['W4/W2_interaction'],0.75)


class MixedTail(unittest.TestCase):
    def test_mixed_counts(self):
        calls = [(0,0,0),(2,1,1),(2,3,0),(4,0,1),(0,0,2),(0,4,0),(0,0,2),(0,4,0)]
        prior = dict(B8W2=dict(singles=2,pairs=3),B16W2=dict(singles=0,pairs=4))
        check_calls(calls,Counter(h3=1,h5=1),prior,tail=True)
        for i in [1,4]:
            with self.assertRaisesRegex(ValueError,'mixed remainder'):
                check_calls(calls[:i]+[calls[i+1]]+calls[i+1:],Counter(h3=1,h5=1),prior,tail=True)

    def test_mirrored_times(self):
        from packed_factorial import TAIL_ARMS
        from summarize_tail import analyze
        block = [dict(variant=a,batch_us_per_query=(1,5)[i] if a=='B8Mix' else 4,
                      singles=2,pairs=1,quads=1,**{'pass':i})
                 for i in (0,1) for a in TAIL_ARMS[::1-2*i]]
        measures, ratios, (forward,reverse) = analyze(block)
        self.assertEqual(measures['B8Mix_converted_pct'],25)
        self.assertEqual(ratios['B8Mix/B8W4'],-25)
        self.assertLess(forward['B8Mix/B8W4'],0)
        self.assertGreater(reverse['B8Mix/B8W4'],0)


class SplitTail(unittest.TestCase):
    def test_partition(self):
        from packed_factorial import check_split
        prior = dict(B8W2=dict(singles=2,pairs=3),B16W2=dict(singles=2,pairs=3))
        calls = [(0,0,0),(2,1,1),(2,3,0),(4,0,1),(2,1,1),(2,3,0),(4,0,1),(2,3,0)]
        check_split(calls,Counter(h3=1,h5=1),prior)
        calls[3] = (2,1,1)
        with self.assertRaisesRegex(ValueError,'split pairs'):
            check_split(calls,Counter(h3=1,h5=1),prior)

    def test_split_effects(self):
        from packed_factorial import SPLIT_ARMS
        from summarize_tail import analyze
        block = [dict(variant=a,batch_us_per_query=3 if a=='B16Mix' else 4,
                      singles=2,pairs={'Only2':1,'Only3':3,'B16Mix':4}.get(a,0),
                      quads=1,**{'pass':i}) for i in (0,1) for a in SPLIT_ARMS]
        measures, effects, _ = analyze(block,split=True)
        self.assertEqual(measures['only2_pair_share_pct'],25)
        self.assertEqual(effects['B16Mix/Only3'],-25)
