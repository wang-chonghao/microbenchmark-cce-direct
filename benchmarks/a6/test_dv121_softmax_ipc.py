import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from run_dv121_softmax_ipc import check_output, prepare_input, verify_fixture, vf_timing
from plot_softmax_prediction_ipc import prediction
from run_dv121_softmax_ipc import PREDICTION
from collections import Counter


class Dv121Tests(unittest.TestCase):
    def test_bundled_predictions(self):
        verify_fixture()
        hist = [Counter(e['op'] for e in prediction(PREDICTION/m/'done_by_cycle.json'))
                for m in ('global', 'local')]
        self.assertEqual(hist[0], hist[1])
        self.assertEqual(sum(hist[0].values()), 553)

    def test_golden_and_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)/'run'
            prepare_input(run)
            values = struct.unpack('<8192f', (run/'input_input.bin').read_bytes())
            output = []
            for r in range(8):
                row = values[r*1024:(r+1)*1024]
                exps = [math.exp(x-max(row)) for x in row]
                output.extend(x/math.fsum(exps) for x in exps)
            (run/'output_output.bin').write_bytes(struct.pack('<8192f', *output))
            (run/'guard_check.txt').write_text('pass: test guards')
            self.assertTrue(check_output(run)['passed'])
            output[0] = 1
            (run/'output_output.bin').write_bytes(struct.pack('<8192f', *output))
            self.assertFalse(check_output(run)['passed'])
            output[0] = float('nan')
            (run/'output_output.bin').write_bytes(struct.pack('<8192f', *output))
            with self.assertRaises(ValueError):
                check_output(run)

    def test_timing_and_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p/'core0.veccore0.instr_popped_log.dump').write_text(
                '[info] [00200] PUSHQ VF addr: 0x1000\n'*2)
            done = p/'core0.veccore0.instr_log.dump'
            done.write_text('[info] [00878] PUSHQ VF, vf_execute_time: 678\n')
            self.assertEqual(vf_timing(p)['vf_total_cycles'], 678)
            done.write_text('')
            with self.assertRaises(ValueError):
                vf_timing(p)


if __name__ == '__main__':
    unittest.main()
