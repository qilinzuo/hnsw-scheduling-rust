from pathlib import Path
import tempfile
import unittest

from work100k import SEEDS, select_budget


class Calibration(unittest.TestCase):
    def test_all_seeds_and_missing_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for seed in SEEDS:
                path = folder/f'{seed}.csv'
                rows = [f'{ef},{949 if seed == 33 and ef == 8192 else 950},1000'
                        for ef in range(8192, 16385, 1024)]
                path.write_text('ef,hits,total\n'+'\n'.join(rows))
            self.assertEqual(select_budget(folder), 9216)
            path.write_text('ef,hits,total\n'+'\n'.join(rows[:-1]))
            with self.assertRaises(ValueError):
                select_budget(folder)


if __name__ == '__main__':
    unittest.main()
