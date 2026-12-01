import math
from pathlib import Path
import struct
import tempfile
import unittest

from run_a6_logit_grad import reference, check, parse_timing, summarize


class LogitGradTests(unittest.TestCase):
    def test_special_values(self):
        self.assertEqual(reference(.5, 2), 8)
        self.assertEqual(reference(-1, 2), 0)
        self.assertEqual(reference(math.inf, 2), 0)
        self.assertTrue(math.isnan(reference(math.nan, 2)))
        self.assertEqual(reference(0, 1), math.inf)
        self.assertEqual(reference(-0., 1), -math.inf)
        self.assertEqual(reference(1, -1), -math.inf)
        self.assertTrue(math.isnan(reference(0, 0)))

    def test_golden_failure(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'input', Path(d)/'output'
            a.write_bytes(struct.pack('<2048f', *([.5]*1024+[1]*1024)))
            b.write_bytes(struct.pack('<1024f', *([4]*1024)))
            self.assertTrue(check(a, b)['passed'])
            b.write_bytes(struct.pack('<1024f', *([math.nan]+[4]*1023)))
            self.assertFalse(check(a, b)['passed'])

    def test_timing_pairing(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'popped', Path(d)/'done'
            a.write_text('[info] [0010] (PC: 0x100) (ID: 001) PUSHQ VF\n'*2)
            b.write_text('[info] [0042] (PC: 0x100) (ID: 001) PUSHQ VF, vf_execute_time: 32\n')
            self.assertEqual(parse_timing([a], [b])['vf_cycles'], 32)
            b.write_text('[info] [0042] (PC: 0x100) (ID: 002) PUSHQ VF, vf_execute_time: 32\n')
            with self.assertRaises(ValueError):
                parse_timing([a], [b])

    def test_missing_not_zero(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(summarize(Path(d), [1]))
            self.assertIn('failed', (Path(d)/'logit_grad_summary.csv').read_text())


if __name__ == '__main__':
    unittest.main()
