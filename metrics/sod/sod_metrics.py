"""Stateful host-only SOD metrics implemented with NumPy and SciPy.

``update_state`` consumes one 2D image pair at a time and synchronizes device
arrays to the host. These metrics are for evaluation loops, not ``fit`` graphs.
"""

import numpy as np

from iseg.metrics.sod.sod_metric_utils import (
    EPS,
    TYPE,
    convolve2d,
    count_nonzero,
    count_polygon_control_points,
    distance_transform_edt,
    filter_conditional_boundary,
    find_contours,
    gaussian_kernel,
    get_adaptive_threshold,
    get_one,
    morphology_dilate,
    morphology_erode,
    safe_divide,
    skeletonize,
    validate_and_normalize_input,
)


class HostMetric:
    def __init__(self, name, **kwargs):
        del kwargs
        self.name = name

    def get_config(self):
        return {"name": self.name}

    def reset_states(self):
        self.reset_state()


class MAEMetric(HostMetric):
    def __init__(self, name="mae", **kwargs):
        super().__init__(name=name, **kwargs)
        self.reset_state()

    def update_state(self, pred, gt, normalize=False, sample_weight=None):
        del sample_weight
        pred, gt = validate_and_normalize_input(pred, gt, normalize)
        self.mae_sum += self._cal_mae(pred, gt)
        self.count += get_one(gt)

    def _cal_mae(self, pred, gt):
        return TYPE(np.mean(np.abs(pred - gt.astype(TYPE))))

    def result(self):
        return safe_divide(self.mae_sum, self.count)

    def reset_state(self):
        self.mae_sum = TYPE(0)
        self.count = TYPE(0)


class SmeasureMetric(HostMetric):
    def __init__(self, alpha=0.5, name="sm", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha = float(alpha)
        self.reset_state()

    def update_state(self, pred, gt, normalize=False, sample_weight=None):
        del sample_weight
        pred, gt = validate_and_normalize_input(pred, gt, normalize)
        self.sm_sum += self._cal_sm(pred, gt)
        self.count += get_one(gt)

    def _cal_sm(self, pred, gt):
        y = np.mean(gt.astype(TYPE))
        if y == 0:
            return TYPE(1.0 - np.mean(pred))
        if y == 1:
            return TYPE(np.mean(pred))
        score = self.alpha * self._object(pred, gt) + (1.0 - self.alpha) * self._region(pred, gt)
        return TYPE(max(0.0, score))

    @staticmethod
    def _s_object(x):
        mean = np.mean(x)
        std = np.std(x)
        return TYPE(2.0 * mean / (mean * mean + 1.0 + std + EPS))

    def _object(self, pred, gt):
        gt_mean = np.mean(gt.astype(TYPE))
        fg_score = self._s_object(pred[gt]) * gt_mean
        bg_score = self._s_object((1.0 - pred)[~gt]) * (1.0 - gt_mean)
        return TYPE(fg_score + bg_score)

    def _region(self, pred, gt):
        h, w = gt.shape
        indices = np.argwhere(gt)
        if len(indices):
            cy, cx = np.rint(np.mean(indices, axis=0)).astype(np.int32) + 1
        else:
            cy, cx = int(np.rint(h / 2.0)) + 1, int(np.rint(w / 2.0)) + 1
        cy = min(max(cy, 1), h)
        cx = min(max(cx, 1), w)
        area = float(h * w)
        w_lt = cy * cx / area
        w_rt = cy * (w - cx) / area
        w_lb = (h - cy) * cx / area
        w_rb = 1.0 - w_lt - w_rt - w_lb
        gt_float = gt.astype(TYPE)
        return TYPE(
            self._ssim(pred[:cy, :cx], gt_float[:cy, :cx]) * w_lt
            + self._ssim(pred[:cy, cx:w], gt_float[:cy, cx:w]) * w_rt
            + self._ssim(pred[cy:h, :cx], gt_float[cy:h, :cx]) * w_lb
            + self._ssim(pred[cy:h, cx:w], gt_float[cy:h, cx:w]) * w_rb
        )

    @staticmethod
    def _ssim(pred, gt):
        n = pred.size
        if n <= 1:
            return TYPE(1.0 if np.array_equal(pred, gt) else 0.0)
        x, y = np.mean(pred), np.mean(gt)
        sigma_x = np.sum(np.square(pred - x)) / (n - 1.0)
        sigma_y = np.sum(np.square(gt - y)) / (n - 1.0)
        sigma_xy = np.sum((pred - x) * (gt - y)) / (n - 1.0)
        alpha = 4.0 * x * y * sigma_xy
        beta = (x * x + y * y) * (sigma_x + sigma_y)
        if alpha != 0:
            return TYPE(alpha / (beta + EPS))
        return TYPE(1.0 if beta == 0 else 0.0)

    def result(self):
        return safe_divide(self.sm_sum, self.count)

    def reset_state(self):
        self.sm_sum = TYPE(0)
        self.count = TYPE(0)

    def get_config(self):
        return {**super().get_config(), "alpha": self.alpha}


class EmeasureMetric(HostMetric):
    def __init__(self, name="em", **kwargs):
        super().__init__(name=name, **kwargs)
        self.reset_state()

    def update_state(self, pred, gt, normalize=False, sample_weight=None):
        del sample_weight
        pred, gt = validate_and_normalize_input(pred, gt, normalize)
        self.gt_fg_numel = count_nonzero(gt)
        self.gt_size = gt.size
        self.adaptive_em_sum += self._cal_adaptive_em(pred, gt)
        self.changeable_em_sum += self._cal_changeable_em(pred, gt)
        self.adaptive_count += get_one(gt)
        self.changeable_count += get_one(gt)

    def _cal_adaptive_em(self, pred, gt):
        return self._cal_em_with_threshold(pred, gt, get_adaptive_threshold(pred))

    def _cal_changeable_em(self, pred, gt):
        return self._cal_em_with_cumsumhistogram(pred, gt)

    def _enhanced_matrix_sum(self, fg_fg, fg_bg, pred_fg, pred_bg):
        parts, combinations = self._generate_parts_numel_combinations(
            fg_fg, fg_bg, pred_fg, pred_bg
        )
        result = 0
        for part, (pred_value, gt_value) in zip(parts, combinations):
            align = 2.0 * pred_value * gt_value / (
                pred_value * pred_value + gt_value * gt_value + EPS
            )
            enhanced = np.square(align + 1.0) / 4.0
            result = result + enhanced * part
        return result

    def _cal_em_with_threshold(self, pred, gt, threshold):
        binary = pred >= threshold
        fg_fg = count_nonzero(binary & gt)
        fg_bg = count_nonzero(binary & ~gt)
        pred_fg = fg_fg + fg_bg
        pred_bg = self.gt_size - pred_fg
        if self.gt_fg_numel == 0:
            enhanced = pred_bg
        elif self.gt_fg_numel == self.gt_size:
            enhanced = pred_fg
        else:
            enhanced = self._enhanced_matrix_sum(fg_fg, fg_bg, pred_fg, pred_bg)
        return TYPE(enhanced / (self.gt_size - 1.0 + EPS))

    def _cal_em_with_cumsumhistogram(self, pred, gt):
        pred_uint8 = (pred * 255.0).astype(np.int32)
        fg_hist = np.bincount(pred_uint8[gt], minlength=256).astype(TYPE)
        bg_hist = np.bincount(pred_uint8[~gt], minlength=256).astype(TYPE)
        fg_fg = np.cumsum(fg_hist[::-1])
        fg_bg = np.cumsum(bg_hist[::-1])
        pred_fg = fg_fg + fg_bg
        pred_bg = self.gt_size - pred_fg
        if self.gt_fg_numel == 0:
            enhanced = pred_bg
        elif self.gt_fg_numel == self.gt_size:
            enhanced = pred_fg
        else:
            enhanced = self._enhanced_matrix_sum(fg_fg, fg_bg, pred_fg, pred_bg)
        return (enhanced / (self.gt_size - 1.0 + EPS)).astype(TYPE)

    def _generate_parts_numel_combinations(
        self, fg_fg_numel, fg_bg_numel, pred_fg_numel, pred_bg_numel
    ):
        fg_fg_numel = np.asarray(fg_fg_numel, dtype=TYPE)
        fg_bg_numel = np.asarray(fg_bg_numel, dtype=TYPE)
        pred_fg_numel = np.asarray(pred_fg_numel, dtype=TYPE)
        pred_bg_numel = np.asarray(pred_bg_numel, dtype=TYPE)
        gt_fg_numel = TYPE(self.gt_fg_numel)
        gt_size = TYPE(self.gt_size)
        bg_fg_numel = gt_fg_numel - fg_fg_numel
        bg_bg_numel = pred_bg_numel - bg_fg_numel
        parts = [fg_fg_numel, fg_bg_numel, bg_fg_numel, bg_bg_numel]
        mean_pred = pred_fg_numel / gt_size
        mean_gt = gt_fg_numel / gt_size
        pred_fg_value = 1.0 - mean_pred
        pred_bg_value = -mean_pred
        gt_fg_value = 1.0 - mean_gt
        gt_bg_value = -mean_gt
        combinations = [
            (pred_fg_value, gt_fg_value),
            (pred_fg_value, gt_bg_value),
            (pred_bg_value, gt_fg_value),
            (pred_bg_value, gt_bg_value),
        ]
        return parts, combinations

    def result(self):
        changeable = safe_divide(self.changeable_em_sum, self.changeable_count)
        return TYPE(np.mean(changeable))

    def reset_state(self):
        self.adaptive_em_sum = TYPE(0)
        self.adaptive_count = TYPE(0)
        self.changeable_em_sum = np.zeros(256, dtype=TYPE)
        self.changeable_count = TYPE(0)
        self.gt_fg_numel = 0
        self.gt_size = 0


class FmeasureMetric(HostMetric):
    def __init__(self, beta=0.3, name="fm", **kwargs):
        super().__init__(name=name, **kwargs)
        self.beta = float(beta)
        self.reset_state()

    def update_state(self, pred, gt, normalize=False, sample_weight=None):
        del sample_weight
        pred, gt = validate_and_normalize_input(pred, gt, normalize)
        self.adaptive_fm_sum += self._cal_adaptive_fm(pred, gt)
        precisions, recalls, changeable = self._cal_pr(pred, gt)
        self.precision_sum += precisions
        self.recall_sum += recalls
        self.changeable_fm_sum += changeable
        self.count += get_one(gt)

    def _cal_adaptive_fm(self, pred, gt):
        binary = pred >= get_adaptive_threshold(pred)
        intersection = count_nonzero(binary & gt)
        if intersection == 0:
            return TYPE(0)
        precision = intersection / count_nonzero(binary)
        recall = intersection / count_nonzero(gt)
        return TYPE((1.0 + self.beta) * precision * recall / (self.beta * precision + recall))

    def _cal_pr(self, pred, gt):
        pred_uint8 = (pred * 255.0).astype(np.int32)
        fg_hist = np.bincount(pred_uint8[gt], minlength=257).astype(TYPE)
        bg_hist = np.bincount(pred_uint8[~gt], minlength=257).astype(TYPE)
        tp = np.cumsum(fg_hist[::-1])
        predicted_positive = tp + np.cumsum(bg_hist[::-1])
        precisions = safe_divide(tp, predicted_positive)
        recalls = tp / max(count_nonzero(gt), 1)
        numerator = (1.0 + self.beta) * precisions * recalls
        changeable = safe_divide(numerator, self.beta * precisions + recalls)
        return precisions, recalls.astype(TYPE), changeable

    def result(self):
        return TYPE(np.mean(safe_divide(self.changeable_fm_sum, self.count)))

    def reset_state(self):
        self.adaptive_fm_sum = TYPE(0)
        self.changeable_fm_sum = np.zeros(257, dtype=TYPE)
        self.precision_sum = np.zeros(257, dtype=TYPE)
        self.recall_sum = np.zeros(257, dtype=TYPE)
        self.count = TYPE(0)

    def get_config(self):
        return {**super().get_config(), "beta": self.beta}


class WeightedFmeasureMetric(HostMetric):
    def __init__(self, beta=1.0, name="wfm", **kwargs):
        super().__init__(name=name, **kwargs)
        self.beta = float(beta)
        self.reset_state()

    def update_state(self, pred, gt, normalize=False, sample_weight=None):
        del sample_weight
        pred, gt = validate_and_normalize_input(pred, gt, normalize)
        self.wfm_sum += self._cal_wfm(pred, gt) if np.any(gt) else TYPE(0)
        self.count += get_one(gt)

    def _cal_wfm(self, pred, gt):
        gt_float = gt.astype(TYPE)
        gt_zero = ~gt
        distance, (index_y, index_x) = distance_transform_edt(
            gt_zero, return_indices=True
        )
        error = np.abs(pred - gt_float)
        propagated = error.copy()
        propagated[gt_zero] = error[index_y[gt_zero], index_x[gt_zero]]
        averaged = convolve2d(
            propagated, gaussian_kernel((7, 7), sigma=5.0), mode="constant"
        )
        minimum = np.where(gt & (averaged < error), averaged, error)
        importance = np.where(
            gt_zero,
            2.0 - np.exp(np.log(0.5) / 5.0 * distance),
            np.ones_like(gt_float),
        )
        weighted_error = minimum * importance
        tpw = np.sum(gt_float) - np.sum(weighted_error[gt])
        fpw = np.sum(weighted_error[gt_zero])
        recall = 1.0 - np.mean(weighted_error[gt])
        precision = tpw / (tpw + fpw + EPS)
        return TYPE(
            (1.0 + self.beta) * recall * precision
            / (recall + self.beta * precision + EPS)
        )

    def result(self):
        return safe_divide(self.wfm_sum, self.count)

    def reset_state(self):
        self.wfm_sum = TYPE(0)
        self.count = TYPE(0)

    def get_config(self):
        return {**super().get_config(), "beta": self.beta}


class HumanCorrectionEffortMeasure(HostMetric):
    def __init__(self, relax=5, epsilon=2.0, name="hce", **kwargs):
        super().__init__(name=name, **kwargs)
        self.relax = int(relax)
        self.epsilon = float(epsilon)
        self.reset_state()

    def update_state(self, pred, gt, normalize=False, sample_weight=None):
        del sample_weight
        pred, gt = validate_and_normalize_input(pred, gt, normalize)
        self.hce_sum += self._cal_hce(pred, gt)
        self.count += get_one(gt)

    def _cal_hce(self, pred, gt):
        gt_skeleton = skeletonize(gt)
        pred_binary = pred > 0.5
        union = gt | pred_binary
        tp = gt & pred_binary
        fp = pred_binary & ~tp
        fn = gt & ~tp
        eroded_union = morphology_erode(
            union, kernel_size=3, iterations=self.relax
        ) > 0

        fp_relaxed = fp & eroded_union
        for _ in range(self.relax):
            fp_relaxed = (morphology_dilate(fp_relaxed) > 0) & ~gt
        fp_relaxed = fp & fp_relaxed
        fn_relaxed = fn & eroded_union
        for _ in range(self.relax):
            fn_relaxed = (morphology_dilate(fn_relaxed) > 0) & ~pred_binary
        fn_relaxed = fn & fn_relaxed
        fn_relaxed |= np.logical_xor(gt_skeleton, tp & gt_skeleton)

        contours_fp = find_contours(fp_relaxed)
        boundaries_fp, independent_fp = filter_conditional_boundary(
            contours_fp, fp_relaxed, tp | fn_relaxed
        )
        contours_fn = find_contours(fn_relaxed)
        boundaries_fn, independent_fn = filter_conditional_boundary(
            contours_fn, fn_relaxed, ~(tp | fp_relaxed | fn_relaxed)
        )
        return TYPE(
            count_polygon_control_points(boundaries_fp, self.epsilon)
            + independent_fp
            + count_polygon_control_points(boundaries_fn, self.epsilon)
            + independent_fn
        )

    def result(self):
        return safe_divide(self.hce_sum, self.count)

    def reset_state(self):
        self.hce_sum = TYPE(0)
        self.count = TYPE(0)

    def get_config(self):
        return {**super().get_config(), "relax": self.relax, "epsilon": self.epsilon}


TFMAEMetric = MAEMetric
TFSmeasureMetric = SmeasureMetric
TFEmeasureMetric = EmeasureMetric
TFFmeasureMetric = FmeasureMetric
TFWeightedFmeasureMetric = WeightedFmeasureMetric
TFHumanCorrectionEffortMeasure = HumanCorrectionEffortMeasure
