import unittest

import numpy as np

from iseg.metrics.sod import (
    EmeasureMetric,
    FmeasureMetric,
    HumanCorrectionEffortMeasure,
    MAEMetric,
    SmeasureMetric,
    WeightedFmeasureMetric,
)
from iseg.metrics.sod.fmeasurev2 import (
    FmeasureHandler,
    FmeasureV2,
    IOUHandler,
    PrecisionHandler,
    RecallHandler,
)


class SodMetricsTest(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:8, :8]
        self.gt = (
            ((y >= 2) & (y <= 5) & (x >= 1) & (x <= 5))
            | ((y >= 4) & (x >= 6))
        ).astype(bool)
        self.pred = ((np.sin(x * 1.7 + y * 2.3) + 1) / 2).astype(np.float32)

    def test_reference_values_and_accumulation(self):
        cases = [
            (MAEMetric, 0.4678368, 0.2339184),
            (SmeasureMetric, 0.36758906, 0.6837945),
            (EmeasureMetric, 0.47682598, 0.7448614),
            (FmeasureMetric, 0.46107063, 0.72762245),
            (WeightedFmeasureMetric, 0.6095985, 0.80479926),
        ]
        for metric_class, reference, averaged_reference in cases:
            with self.subTest(metric=metric_class.__name__):
                metric = metric_class()
                metric.update_state(self.pred, self.gt, normalize=False)
                np.testing.assert_allclose(metric.result(), reference, rtol=2e-5, atol=2e-6)
                metric.update_state(self.gt.astype(np.float32), self.gt, normalize=False)
                np.testing.assert_allclose(
                    metric.result(), averaged_reference, rtol=2e-5, atol=2e-6
                )
                metric.reset_state()
                np.testing.assert_allclose(metric.result(), 0.0)

    def test_fmeasure_v2_reference_curves(self):
        cases = [
            (PrecisionHandler, 0.5151515, 0.4688811, [0, 0.5217391, 0.5, 0.46341464, 0.4375]),
            (RecallHandler, 0.60714287, 0.5382254, [0, 0.42857143, 0.60714287, 0.6785714, 1]),
            (IOUHandler, 0.38636363, 0.31962013, [0, 0.30769232, 0.37777779, 0.38, 0.4375]),
            (FmeasureHandler, 0.53381634, 0.46287167, [0, 0.49681532, 0.5212264, 0.49999997, 0.5027624]),
        ]
        evaluator = FmeasureV2()
        for index, (handler_class, binary, mean, points) in enumerate(cases):
            handler = handler_class(True, True, with_binary=True)
            evaluator.add_handler(str(index), handler)
            handler.update_state(self.pred, self.gt, normalize=False)
            result = handler.result()
            np.testing.assert_allclose(result["adaptive"], 0.0)
            np.testing.assert_allclose(result["binary"], binary, rtol=1e-5)
            np.testing.assert_allclose(result["dynamic"].mean(), mean, rtol=1e-5)
            np.testing.assert_allclose(
                result["dynamic"][[0, 64, 128, 192, 255]], points, rtol=1e-5
            )
        self.assertEqual(set(evaluator.result()), {"0", "1", "2", "3"})
        evaluator.reset_state()
        self.assertTrue(all(value == 0 for value in evaluator.result()["0"]["dynamic"]))

    def test_hce_and_normalized_mae(self):
        perfect = self.gt.astype(np.float32)
        metric = HumanCorrectionEffortMeasure(relax=1, epsilon=1.0)
        metric.update_state(perfect, self.gt, normalize=False)
        np.testing.assert_allclose(metric.result(), 0.0)
        metric.reset_state()
        metric.update_state(np.roll(perfect, 1, axis=1), self.gt, normalize=False)
        np.testing.assert_allclose(metric.result(), 3.0)

        mae = MAEMetric()
        mae.update_state(
            np.asarray([[0, 255], [128, 255]], np.uint8),
            np.asarray([[0, 255], [0, 255]], np.uint8),
            normalize=True,
        )
        np.testing.assert_allclose(mae.result(), np.mean(np.abs([0, 0, 128 / 255, 0])))


if __name__ == "__main__":
    unittest.main()
