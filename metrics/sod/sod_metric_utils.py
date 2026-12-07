"""Host-only NumPy/SciPy utilities for salient-object evaluation.

Inputs are converted with ``np.asarray`` and results are NumPy values. These
functions are intentionally outside Keras/JAX transformation boundaries.
"""

import math

import numpy as np
from scipy import ndimage


TYPE = np.float32
EPS = np.finfo(np.float64).eps
PI = math.pi


def _as_numpy(value):
    return np.asarray(value)


def validate_and_normalize_input(pred, gt, normalize=True):
    pred = _as_numpy(pred)
    gt = _as_numpy(gt)
    if pred.shape != gt.shape:
        raise ValueError(
            f"Shape mismatch between prediction {pred.shape} and ground truth {gt.shape}"
        )
    if pred.ndim != 2:
        raise ValueError(f"SOD metrics expect single 2D images, got {pred.shape}")
    if normalize:
        return prepare_data(pred, gt)
    return pred.astype(TYPE, copy=False), gt.astype(bool, copy=False)


def get_one(ref_tensor=None):
    del ref_tensor
    return TYPE(1.0)


def prepare_data(pred, gt):
    gt = _as_numpy(gt) > 128
    pred = _as_numpy(pred).astype(TYPE) / 255.0
    pred_max = np.max(pred)
    pred_min = np.min(pred)
    if pred_max != pred_min:
        pred = (pred - pred_min) / (pred_max - pred_min)
    return pred.astype(TYPE, copy=False), gt


def get_adaptive_threshold(matrix, max_value=1.0):
    return TYPE(min(2.0 * float(np.mean(matrix)), max_value))


def histogram(values, bins, min_val, max_val):
    values = _as_numpy(values).astype(TYPE).reshape(-1)
    bin_width = (max_val - min_val) / float(bins)
    indices = ((values - min_val) / bin_width).astype(np.int32)
    indices = np.clip(indices, 0, bins - 1)
    return np.bincount(indices, minlength=bins).astype(TYPE)


def safe_divide(numerator, denominator):
    numerator = _as_numpy(numerator).astype(TYPE)
    denominator = _as_numpy(denominator).astype(TYPE)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    result = np.where(denominator == 0, np.zeros_like(numerator), result)
    if result.ndim == 0:
        return TYPE(result)
    return result.astype(TYPE, copy=False)


def convolve2d(image, kernel, mode="constant", cval=0.0):
    return ndimage.convolve(
        _as_numpy(image).astype(TYPE),
        _as_numpy(kernel).astype(TYPE),
        mode=mode,
        cval=float(cval),
    ).astype(TYPE)


def gaussian_kernel(shape=(7, 7), sigma=5.0):
    m, n = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    y, x = np.mgrid[-m : m + 1 : 1, -n : n + 1 : 1].astype(TYPE)
    kernel = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma)).astype(TYPE)
    kernel[kernel < EPS * np.max(kernel)] = 0
    total = np.sum(kernel)
    if total != 0:
        kernel /= total
    return kernel


def sobel_edge(mask):
    mask = _as_numpy(mask).astype(TYPE)
    sx = np.asarray([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=TYPE)
    sy = np.asarray([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=TYPE)
    gx = convolve2d(mask, sx)
    gy = convolve2d(mask, sy)
    return (np.sqrt(gx * gx + gy * gy) > 0).astype(TYPE)


def distance_transform_edt(mask, return_indices=False):
    mask = _as_numpy(mask).astype(bool)
    if return_indices:
        distance, indices = ndimage.distance_transform_edt(
            mask, return_indices=True
        )
        return distance.astype(TYPE), tuple(index.astype(np.int32) for index in indices)
    return ndimage.distance_transform_edt(mask).astype(TYPE)


def label_connected_components(mask):
    structure = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    labels, _ = ndimage.label(_as_numpy(mask).astype(bool), structure=structure)
    return labels.astype(np.int32)


def morphology_dilate(mask, kernel_size=3, iterations=1):
    structure = np.ones((kernel_size, kernel_size), dtype=bool)
    result = ndimage.binary_dilation(
        _as_numpy(mask).astype(bool), structure=structure, iterations=iterations
    )
    return result.astype(TYPE)


def morphology_erode(mask, kernel_size=3, iterations=1):
    structure = np.ones((kernel_size, kernel_size), dtype=bool)
    result = ndimage.binary_erosion(
        _as_numpy(mask).astype(bool), structure=structure, iterations=iterations
    )
    return result.astype(TYPE)


def skeletonize(mask):
    image = _as_numpy(mask).astype(bool)
    skeleton = np.zeros_like(image)
    structure = np.ones((3, 3), dtype=bool)
    while np.any(image):
        eroded = ndimage.binary_erosion(image, structure=structure)
        opened = ndimage.binary_dilation(eroded, structure=structure)
        skeleton |= image & ~opened
        image = eroded
    return skeleton


def count_nonzero(tensor):
    return int(np.count_nonzero(_as_numpy(tensor)))


def filter2d(image, kernel):
    return ndimage.correlate(
        _as_numpy(image).astype(TYPE),
        _as_numpy(kernel).astype(TYPE),
        mode="reflect",
    ).astype(TYPE)


def rgb_to_lab(image):
    rgb = _as_numpy(image).astype(TYPE) / 255.0
    rgb = np.where(
        rgb > 0.04045, np.power((rgb + 0.055) / 1.055, 2.4), rgb / 12.92
    )
    rgb_to_xyz = np.asarray(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=TYPE,
    )
    xyz = np.tensordot(rgb, rgb_to_xyz, axes=([-1], [1]))
    xyz /= np.asarray([0.95047, 1.0, 1.08883], dtype=TYPE)
    xyz = np.where(
        xyz > 0.008856,
        np.power(xyz, 1.0 / 3.0),
        (903.3 * xyz + 16.0) / 116.0,
    )
    return np.stack(
        [
            116.0 * xyz[..., 1] - 16.0,
            500.0 * (xyz[..., 0] - xyz[..., 1]),
            200.0 * (xyz[..., 1] - xyz[..., 2]),
        ],
        axis=-1,
    ).astype(TYPE)


def delta_e2000(lab1, lab2):
    lab1 = _as_numpy(lab1).astype(TYPE)
    lab2 = _as_numpy(lab2).astype(TYPE)
    l1, a1, b1 = np.moveaxis(lab1, -1, 0)
    l2, a2, b2 = np.moveaxis(lab2, -1, 0)
    c1 = np.sqrt(a1 * a1 + b1 * b1)
    c2 = np.sqrt(a2 * a2 + b2 * b2)
    c_bar = (c1 + c2) / 2.0
    c_bar_7 = np.power(c_bar, 7.0)
    g = 0.5 * (1.0 - np.sqrt(c_bar_7 / (c_bar_7 + 25.0**7)))
    a1p = a1 * (1.0 + g)
    a2p = a2 * (1.0 + g)
    c1p = np.sqrt(a1p * a1p + b1 * b1)
    c2p = np.sqrt(a2p * a2p + b2 * b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    delta_l = l2 - l1
    delta_c = c2p - c1p
    h_diff = h2p - h1p
    c_product = c1p * c2p
    delta_h_deg = np.where(
        c_product == 0,
        0.0,
        np.where(
            np.abs(h_diff) <= 180.0,
            h_diff,
            np.where(h_diff > 180.0, h_diff - 360.0, h_diff + 360.0),
        ),
    )
    delta_h = 2.0 * np.sqrt(c_product) * np.sin(np.radians(delta_h_deg) / 2.0)
    l_bar = (l1 + l2) / 2.0
    c_bar_p = (c1p + c2p) / 2.0
    h_sum = h1p + h2p
    h_bar = np.where(
        c_product == 0,
        h_sum,
        np.where(
            np.abs(h_diff) <= 180.0,
            h_sum / 2.0,
            np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0, (h_sum - 360.0) / 2.0),
        ),
    )
    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar))
        + 0.32 * np.cos(np.radians(3.0 * h_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar - 63.0))
    )
    delta_theta = 30.0 * np.exp(-np.square((h_bar - 275.0) / 25.0))
    c_bar_p_7 = np.power(c_bar_p, 7.0)
    rc = 2.0 * np.sqrt(c_bar_p_7 / (c_bar_p_7 + 25.0**7))
    l_term = np.square(l_bar - 50.0)
    sl = 1.0 + 0.015 * l_term / np.sqrt(20.0 + l_term)
    sc = 1.0 + 0.045 * c_bar_p
    sh = 1.0 + 0.015 * c_bar_p * t
    rt = -np.sin(np.radians(2.0 * delta_theta)) * rc
    return np.sqrt(
        np.square(delta_l / sl)
        + np.square(delta_c / sc)
        + np.square(delta_h / sh)
        + rt * (delta_c / sc) * (delta_h / sh)
    ).astype(TYPE)


def extract_patches(image, mask, patch_size, stride):
    image = _as_numpy(image).astype(TYPE)
    mask = _as_numpy(mask).astype(TYPE)
    h, w = image.shape[:2]
    pad_h = (stride - (h - patch_size) % stride) % stride
    pad_w = (stride - (w - patch_size) % stride) % stride
    image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant")
    image_patches = np.lib.stride_tricks.sliding_window_view(
        image, (patch_size, patch_size), axis=(0, 1)
    )[::stride, ::stride]
    mask_patches = np.lib.stride_tricks.sliding_window_view(
        mask, (patch_size, patch_size)
    )[::stride, ::stride]
    grid_y, grid_x = np.mgrid[
        0 : image.shape[0] - patch_size + 1 : stride,
        0 : image.shape[1] - patch_size + 1 : stride,
    ]
    indices = np.stack([grid_y.reshape(-1), grid_x.reshape(-1)], axis=1)
    image_patches = image_patches.reshape(len(indices), -1)
    mask_patches = mask_patches.reshape(len(indices), -1)
    valid = np.all(mask_patches > 0, axis=1)
    return indices[valid].astype(np.int32), image_patches[valid]


def nearest_neighbors_with_spatial(
    reference_features,
    query_features,
    reference_coords,
    query_coords,
    lambda_spatial=20.0,
):
    reference_features = _as_numpy(reference_features).astype(TYPE)
    query_features = _as_numpy(query_features).astype(TYPE)
    reference_coords = _as_numpy(reference_coords).astype(TYPE)
    query_coords = _as_numpy(query_coords).astype(TYPE)
    all_coords = np.concatenate([reference_coords, query_coords], axis=0)
    mean = np.mean(all_coords, axis=0)
    std = np.std(all_coords, axis=0) + EPS
    reference = np.concatenate(
        [reference_features, lambda_spatial * (reference_coords - mean) / std], axis=1
    )
    query = np.concatenate(
        [query_features, lambda_spatial * (query_coords - mean) / std], axis=1
    )
    distances = (
        np.sum(query * query, axis=1, keepdims=True)
        + np.sum(reference * reference, axis=1)[None, :]
        - 2.0 * query @ reference.T
    )
    return np.argmin(distances, axis=1).astype(np.int32)[:, None]


def find_contours(mask):
    return np.argwhere(sobel_edge(mask) > 0).astype(np.int32)


def approx_poly_dp(points, epsilon):
    points = _as_numpy(points).astype(TYPE)
    if len(points) <= 2:
        return points.copy()

    def rdp(values):
        if len(values) <= 2:
            return values
        start, end = values[0], values[-1]
        line = end - start
        length_sq = np.sum(line * line) + EPS
        t = np.clip(np.sum((values - start) * line, axis=1) / length_sq, 0.0, 1.0)
        projections = start + t[:, None] * line
        distances = np.sqrt(np.sum(np.square(values - projections), axis=1))
        index = int(np.argmax(distances))
        if distances[index] <= epsilon:
            return np.stack([start, end])
        left = rdp(values[: index + 1])
        right = rdp(values[index:])
        return np.concatenate([left[:-1], right], axis=0)

    return rdp(points)


def filter_conditional_boundary(contour_points, mask, condition):
    contour_points = _as_numpy(contour_points).astype(np.int32)
    condition = morphology_dilate(condition, kernel_size=3) > 0
    labels = label_connected_components(mask)
    if not len(contour_points):
        return contour_points, 0
    valid = condition[contour_points[:, 0], contour_points[:, 1]]
    filtered = contour_points[valid]
    if not len(filtered):
        return filtered, 0
    point_labels = labels[filtered[:, 0], filtered[:, 1]]
    independent_count = int(np.count_nonzero(np.unique(point_labels) > 0))
    return filtered, independent_count


def count_polygon_control_points(boundary_points, epsilon):
    if not len(boundary_points):
        return 0
    return len(approx_poly_dp(boundary_points, epsilon))


get_one_tensor = get_one
tf_histogram = histogram
tf_convolve2d = convolve2d
tf_gaussian_kernel = gaussian_kernel
tf_sobel_edge = sobel_edge
tf_distance_transform_edt = distance_transform_edt
tf_label_connected_components = label_connected_components
tf_morphology_dilate = morphology_dilate
tf_morphology_erode = morphology_erode
tf_skeletonize = skeletonize
tf_count_nonzero = count_nonzero
tf_filter2d = filter2d
tf_rgb_to_lab = rgb_to_lab
tf_delta_e2000 = delta_e2000
tf_extract_patches = extract_patches
tf_nearest_neighbors_with_spatial = nearest_neighbors_with_spatial
tf_find_contours = find_contours
tf_approx_poly_dp = approx_poly_dp
tf_filter_conditional_boundary = filter_conditional_boundary
tf_count_polygon_control_points = count_polygon_control_points
