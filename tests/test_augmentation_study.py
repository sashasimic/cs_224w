import unittest

import numpy as np
import torch

from epgnn.augmentation_study import AddedWindows, CALENDAR, MixedWindows, scenario_inputs
from epgnn.models.gat_scope import GatherBatches


class TestScenarioWindows(unittest.TestCase):
    def test_window_stays_in_its_path_and_excludes_the_target(self):
        shape = (2, 14, 24, 2)
        prices = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        calendar = np.zeros((*shape, len(CALENDAR)), dtype=np.float32)
        offsets = np.full((2, 14), -13)
        features = {"hist": 1, "xday": 2 + len(CALENDAR), "curves": 72}
        stats = {name: {"mean": [0] * n, "std": [1] * n} for name, n in features.items()}
        raw, days = scenario_inputs(prices, calendar, offsets, 168, stats)
        np.testing.assert_array_equal(days, [*range(8, 14), *range(22, 28)])

        modified = prices.copy()
        modified[:, 8:] += 1_000
        future, _ = scenario_inputs(modified, calendar, offsets, 168, stats)
        keys = np.array([8, 22])
        left = GatherBatches(raw, days, 2, 168, False).batch(keys)
        right = GatherBatches(future, days, 2, 168, False).batch(keys)
        torch.testing.assert_close(left["hist"], right["hist"])
        torch.testing.assert_close(left["xday"], right["xday"])
        self.assertFalse(torch.equal(left["target"], right["target"]))
        self.assertGreaterEqual(left["hist"][1].min().item(), prices[1].min().item())
        self.assertLess(left["hist"][0].max().item(), prices[1].min().item())

    def test_mixture_replaces_whole_windows_without_expanding_epoch(self):
        class Real:
            days = np.arange(100)

            def __iter__(self):
                for start in range(0, 100, 16):
                    values = torch.arange(start, min(100, start + 16))
                    yield {"hist": values[:, None, None], "target": values[:, None]}

        class Simulated:
            days = np.arange(30)

            def batch(self, days):
                values = -1 - torch.as_tensor(days)
                return {"hist": values[:, None, None], "target": values[:, None]}

        batches = list(MixedWindows(Real(), Simulated(), seed=0))
        self.assertEqual([len(batch["hist"]) for batch in batches], [16] * 6 + [4])
        history = torch.cat([batch["hist"] for batch in batches]).flatten()
        targets = torch.cat([batch["target"] for batch in batches]).flatten()
        self.assertEqual(int((history < 0).sum()), 10)
        torch.testing.assert_close(history, targets)

    def test_additive_mixture_keeps_every_real_window_once(self):
        class Windows:
            def __init__(self, days):
                self.days = days
                self.rng = np.random.default_rng(0)
                self.b = 16

            def batch(self, days):
                values = torch.as_tensor(days[:, None])
                return {"hist": values, "target": values}

        real = Windows(np.arange(80))
        simulated = Windows(-np.arange(1, 31))
        batches = list(AddedWindows(real, simulated, seed=0, ratio=0.20))
        history = torch.cat([batch["hist"] for batch in batches]).flatten()
        targets = torch.cat([batch["target"] for batch in batches]).flatten()
        self.assertEqual(len(history), 100)
        self.assertEqual(int((history < 0).sum()), 20)
        torch.testing.assert_close(history[history >= 0].sort().values, torch.arange(80))
        torch.testing.assert_close(history, targets)


if __name__ == "__main__":
    unittest.main()
