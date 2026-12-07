"""Host-only binary confusion statistics and F-measure handlers."""

import abc

import numpy as np

from iseg.metrics.sod.sod_metric_utils import (
    TYPE,
    get_adaptive_threshold,
    safe_divide,
    validate_and_normalize_input,
)
from iseg.metrics.sod.sod_metrics import HostMetric


class BaseHandler(HostMetric, abc.ABC):
    default_name = "base_handler"

    def __init__(
        self,
        with_dynamic,
        with_adaptive,
        *,
        with_binary=False,
        sample_based=True,
        name=None,
        **kwargs,
    ):
        super().__init__(name=name or self.default_name, **kwargs)
        self.with_dynamic = bool(with_dynamic)
        self.with_adaptive = bool(with_adaptive)
        self.with_binary = bool(with_binary)
        self.sample_based = bool(sample_based)
        self.reset_state()

    @abc.abstractmethod
    def compute_metric(self, tp, fp, tn, fn):
        pass

    def update_state(self, pred, gt, normalize=True, sample_weight=None):
        del sample_weight
        pred, gt = validate_and_normalize_input(pred, gt, normalize)
        fg = TYPE(np.count_nonzero(gt))
        bg = TYPE(gt.size) - fg
        if self.with_dynamic:
            statistics = self._dynamically_binarizing(pred, gt, fg, bg)
            self.dynamic_results_sum += self.compute_metric(**statistics)
            self.dynamic_count += 1
        if self.with_adaptive:
            statistics = self._adaptively_binarizing(pred, gt, fg, bg)
            self.adaptive_results_sum += self.compute_metric(**statistics)
            self.adaptive_count += 1
        if self.with_binary:
            statistics = self._get_statistics(pred > 0.5, gt, fg, bg)
            if self.sample_based:
                self.binary_results_sum += self.compute_metric(**statistics)
                self.binary_count += 1
            else:
                self.binary_tp += statistics["tp"]
                self.binary_fp += statistics["fp"]
                self.binary_tn += statistics["tn"]
                self.binary_fn += statistics["fn"]

    @staticmethod
    def _get_statistics(binary, gt, fg, bg):
        binary = binary.astype(bool)
        tp = TYPE(np.count_nonzero(binary & gt))
        fp = TYPE(np.count_nonzero(binary & ~gt))
        return {"tp": tp, "fp": fp, "tn": bg - fp, "fn": fg - tp}

    def _adaptively_binarizing(self, pred, gt, fg, bg):
        return self._get_statistics(
            pred >= get_adaptive_threshold(pred, max_value=1.0), gt, fg, bg
        )

    @staticmethod
    def _dynamically_binarizing(pred, gt, fg, bg):
        pred_uint8 = (pred * 255.0).astype(np.int32)
        tp_hist = np.bincount(pred_uint8[gt], minlength=256).astype(TYPE)
        fp_hist = np.bincount(pred_uint8[~gt], minlength=256).astype(TYPE)
        tp = np.cumsum(tp_hist[::-1])
        fp = np.cumsum(fp_hist[::-1])
        return {"tp": tp, "fp": fp, "tn": bg - fp, "fn": fg - tp}

    def result(self):
        results = {}
        if self.with_dynamic:
            results["dynamic"] = safe_divide(
                self.dynamic_results_sum, self.dynamic_count
            )
        if self.with_adaptive:
            results["adaptive"] = safe_divide(
                self.adaptive_results_sum, self.adaptive_count
            )
        if self.with_binary:
            if self.sample_based:
                results["binary"] = safe_divide(
                    self.binary_results_sum, self.binary_count
                )
            else:
                results["binary"] = self.compute_metric(
                    self.binary_tp, self.binary_fp, self.binary_tn, self.binary_fn
                )
        return results

    def reset_state(self):
        if self.with_dynamic:
            self.dynamic_results_sum = np.zeros(256, dtype=TYPE)
            self.dynamic_count = TYPE(0)
        if self.with_adaptive:
            self.adaptive_results_sum = TYPE(0)
            self.adaptive_count = TYPE(0)
        if self.with_binary and self.sample_based:
            self.binary_results_sum = TYPE(0)
            self.binary_count = TYPE(0)
        if self.with_binary and not self.sample_based:
            self.binary_tp = TYPE(0)
            self.binary_fp = TYPE(0)
            self.binary_tn = TYPE(0)
            self.binary_fn = TYPE(0)

    def get_config(self):
        return {
            **super().get_config(),
            "with_dynamic": self.with_dynamic,
            "with_adaptive": self.with_adaptive,
            "with_binary": self.with_binary,
            "sample_based": self.sample_based,
        }


class IOUHandler(BaseHandler):
    default_name = "iou"

    def compute_metric(self, tp, fp, tn, fn):
        return safe_divide(tp, tp + fp + fn)


class SpecificityHandler(BaseHandler):
    default_name = "specificity"

    def compute_metric(self, tp, fp, tn, fn):
        return safe_divide(tn, tn + fp)


TNRHandler = SpecificityHandler


class DICEHandler(BaseHandler):
    default_name = "dice"

    def compute_metric(self, tp, fp, tn, fn):
        return safe_divide(2.0 * tp, 2.0 * tp + fn + fp)


class OverallAccuracyHandler(BaseHandler):
    default_name = "overall_accuracy"

    def compute_metric(self, tp, fp, tn, fn):
        return safe_divide(tp + tn, tp + fp + tn + fn)


class KappaHandler(BaseHandler):
    default_name = "kappa"

    def compute_metric(self, tp, fp, tn, fn):
        total = tp + fp + tn + fn
        accuracy = safe_divide(tp + tn, total)
        hypothetical = safe_divide(
            (tp + fp) * (tp + fn) + (tn + fn) * (tn + tp),
            np.square(total),
        )
        return safe_divide(accuracy - hypothetical, 1.0 - hypothetical)


class PrecisionHandler(BaseHandler):
    default_name = "precision"

    def compute_metric(self, tp, fp, tn, fn):
        return safe_divide(tp, tp + fp)


class RecallHandler(BaseHandler):
    default_name = "recall"

    def compute_metric(self, tp, fp, tn, fn):
        return safe_divide(tp, tp + fn)


TPRHandler = RecallHandler
SensitivityHandler = RecallHandler


class FPRHandler(BaseHandler):
    default_name = "fpr"

    def compute_metric(self, tp, fp, tn, fn):
        return safe_divide(fp, tn + fp)


class BERHandler(BaseHandler):
    default_name = "ber"

    def compute_metric(self, tp, fp, tn, fn):
        return 1.0 - 0.5 * (
            safe_divide(tp, tp + fn) + safe_divide(tn, tn + fp)
        )


class FmeasureHandler(BaseHandler):
    default_name = "fmeasure"

    def __init__(self, *args, beta=0.3, **kwargs):
        self.beta = float(beta)
        super().__init__(*args, **kwargs)

    def compute_metric(self, tp, fp, tn, fn):
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        return safe_divide(
            (self.beta + 1.0) * precision * recall,
            self.beta * precision + recall,
        )

    def get_config(self):
        return {**super().get_config(), "beta": self.beta}


class FmeasureV2(HostMetric):
    def __init__(self, metric_handlers=None, name="fmeasure_v2", **kwargs):
        super().__init__(name=name, **kwargs)
        self._metric_handlers = dict(metric_handlers or {})

    def add_handler(self, handler_name, metric_handler):
        self._metric_handlers[handler_name] = metric_handler

    def update_state(self, pred, gt, normalize=True, sample_weight=None):
        del sample_weight
        if not self._metric_handlers:
            raise ValueError("Add a metric handler before calling update_state")
        for handler in self._metric_handlers.values():
            handler.update_state(pred, gt, normalize=normalize)

    def result(self):
        return {name: handler.result() for name, handler in self._metric_handlers.items()}

    def reset_state(self):
        for handler in self._metric_handlers.values():
            handler.reset_state()


TFBaseHandler = BaseHandler
TFIOUHandler = IOUHandler
TFSpecificityHandler = SpecificityHandler
TFTNRHandler = TNRHandler
TFDICEHandler = DICEHandler
TFOverallAccuracyHandler = OverallAccuracyHandler
TFKappaHandler = KappaHandler
TFPrecisionHandler = PrecisionHandler
TFRecallHandler = RecallHandler
TFTPRHandler = TPRHandler
TFSensitivityHandler = SensitivityHandler
TFFPRHandler = FPRHandler
TFBERHandler = BERHandler
TFFmeasureHandler = FmeasureHandler
TFFmeasureV2 = FmeasureV2
