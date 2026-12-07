import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import accuracy_curves as ac


class TestAccuracyCurves(unittest.TestCase):
    def test_includes_each_flow_in_order(self):
        np.testing.assert_allclose(
            ac.cumulative_accuracy([0, 1, 0], [False, False, False]),
            [1, 0.5, 2 / 3],
        )

    def test_aggregates_matched_positions_with_sample_deviation(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f'seed{seed}.json' for seed in range(2)]
            for path, values in zip(paths, ([1, 0.5, 2 / 3], [0, 0.5, 2 / 3])):
                ac.save_curve(path.with_suffix('.npy'), values)
                path.write_text(json.dumps({
                    'test_accuracy_curve': path.with_suffix('.npy').name,
                    'test': {'accuracy': 2 / 3, 'tp': 1, 'tn': 1, 'fp': 1, 'fn': 0},
                }))
            mean, std = ac.aggregate_curves(paths)
        np.testing.assert_allclose(mean, [0.5, 0.5, 2 / 3])
        np.testing.assert_allclose(std, [2 ** -0.5, 0, 0])

    def test_rejects_old_runs_without_curves(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'seed0.json'
            path.write_text('{"test": {"accuracy": 0.5}}')
            with self.assertRaisesRegex(ValueError, 'seed0.json'):
                ac.aggregate_curves([path])
