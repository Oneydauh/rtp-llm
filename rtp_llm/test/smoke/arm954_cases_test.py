import hashlib
import struct
import unittest
from unittest.mock import patch

import torch

import arm954_cases as cases


class Rows(unittest.TestCase):
    def test_speculative_rows_and_fail_closed(self):
        ids = list(range(783))
        sha = hashlib.sha256(struct.pack("<783i", *ids)).hexdigest()
        six = cases.CASES["long_cache_hit"][1]
        proposed = [294, 33, 66]
        grid = torch.zeros(4, 9000)
        grid[1, 6394], grid[1, 8331] = 12, 13
        grid[0, 16], grid[0, 294] = 22, 23
        with patch.object(cases, "INPUT", sha):
            cold = cases.capture_row("long_uncached", ids + six, proposed, grid, 0)
            self.assertEqual((cold["row"], cold["logits"]), (1, [12., 13.]))
            hot = cases.capture_row("long_cache_hit", ids + six, proposed, grid, 512)
            self.assertEqual((hot["row"], hot["logits"]), (0, [22., 23.]))
            self.assertIsNone(cases.capture_row("long_uncached", ids + six, [8, 33, 66], grid, 0))
            for wrong_ids, wrong_cache in [(ids, 256), (ids[::-1], 512)]:
                with self.assertRaises(ValueError):
                    cases.capture_row("long_cache_hit", wrong_ids + six, proposed, grid, wrong_cache)


if __name__ == "__main__":
    unittest.main()
