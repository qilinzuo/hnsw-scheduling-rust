import contextlib
import io
from pathlib import Path
import struct
import tempfile
import unittest

from sift100k import ARMS, matrix
from summarize_sift100k import summarize


class SiftProtocol(unittest.TestCase):
    def test_matrix(self):
        raw = b''.join(struct.pack('<I128f', 128, *([i]*128)) for i in [1, 2, 3])
        self.assertEqual(matrix(raw, [2, 0]), struct.pack('<QQ256f', 2, 128, *([3]*128+[1]*128)))
        with self.assertRaises(ValueError):
            matrix(bytes(516), [0])

    def test_rotation_and_missing_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'calibration.csv').write_text('ef,hits,total\n128,960,1000\n256,970,1000\n')
            for i, seed in enumerate([11, 22, 33]):
                for first in range(i, i+5):
                    stem = root/f's{seed}-p{first}'
                    stem.with_suffix('.log').write_text(f'{seed}\nBATCH_VERIFIED,1000,0.95\n')
                    rows = ['variant,n,dimension,queries,ef_search,repeats,top_k,recall,batch_us_per_query']
                    for k in range(4):
                        j = (first+k) % 4
                        rows.append(f'{ARMS[j]},100000,128,10000,256,10,10,0.95,{[100,80,50,25][j]}')
                    stem.with_suffix('.csv').write_text('\n'.join(rows))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                summarize(root)
                self.assertIn('PackedB8W2/PackedOriginal -50.00 -50.00 -50.00', output.getvalue())
                self.assertIn('ef=256 recall=95.00% pass', output.getvalue())
                stem.with_suffix('.csv').write_text('\n'.join(rows[:-1]))
                with self.assertRaises(ValueError):
                    summarize(root)


if __name__ == '__main__':
    unittest.main()
