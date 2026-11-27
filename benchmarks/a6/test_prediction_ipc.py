import json
from pathlib import Path
import tempfile
import unittest

from plot_softmax_prediction_ipc import prediction, window_ipc


class PredictionIpcTests(unittest.TestCase):
    def test_window_and_zero_tail(self):
        self.assertEqual(window_ipc([2, 0, 1, 0, 0], 2), [1, 1, .5, .5, 0])

    def test_compute_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'done.json'
            events = [dict(inst_id=i, cy=10+i, op=op, op_class=cls)
                      for i, (op, cls) in enumerate([
                          ('VADD', 'COMPUTE'), ('VLDS', 'LOAD'),
                          ('VSTS', 'STORE'), ('PSET_B32', 'COMPUTE')])]
            path.write_text('\n'.join(json.dumps(e) for e in events))
            self.assertEqual(prediction(path), [dict(cycle=10, op='RV_VADD')])
            path.write_text('\n'.join(json.dumps(e) for e in [events[0], events[0]]))
            with self.assertRaises(ValueError):
                prediction(path)


if __name__ == '__main__':
    unittest.main()
