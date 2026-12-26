import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curing.fields import geometry
from curing.replay import slice_target, accumulate
from curing.search import group_inputs, signed_distance
from curing.decisions import BoundaryResponses


class Regression(unittest.TestCase):
    def test_threshold(self):
        dose = np.zeros((200, 300))
        dose[:3, 110:122] = 1
        dose[1, 115] = 0
        dose[9, 125] = 2
        self.assertEqual(int(geometry(dose).sum()), 36)

    def test_groups(self):
        settings = group_inputs([[1.6, 0.3]])[0]
        self.assertEqual(len(np.unique(settings[:, :2], axis=0)), 16)
        np.testing.assert_array_equal(settings[0, :2], [60.0, 17500.0])
        self.assertEqual(signed_distance(np.ones((200, 300), bool)).shape, (64, 96))

    def test_slice(self):
        self.assertEqual(slice_target(58).sum(), 249338)

    def test_superposition(self):
        bank = np.full((16, 27, 27), 0.6, dtype=np.float32)
        out = accumulate(np.array([[52, 52], [52, 57], [102, 102]]), np.array([0, 1, -1]), bank)
        self.assertAlmostEqual(out[52, 54], 1.2, places=6)
        self.assertEqual(out[102, 102], 0)

    def test_cached_inputs(self):
        model = BoundaryResponses.__new__(BoundaryResponses)
        model.inputs = np.ones((2, 4))
        model.outputs = np.zeros((2, 64, 96))
        model.start = 0
        with self.assertRaises(AssertionError):
            model.predict_sdf(np.zeros((2, 4), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
