# ===================================================================
# MIT License
# Copyright (c) 2023 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import jax
import jax.numpy as jnp


NEIGHBOR_OFFSETS = [
    [-1, 0],
    [0, -1],
    [0, 1],
    [1, 0],
]

NEIGHBORS_COORDS = jnp.asarray(NEIGHBOR_OFFSETS, dtype=jnp.int32)
NEIGHBORS_COORDS_V = NEIGHBORS_COORDS[:, 0]
NEIGHBORS_COORDS_U = NEIGHBORS_COORDS[:, 1]


@jax.jit
def label_components(binary_img):
    """Label 4-connected foreground components in a batch of binary images."""
    binary_img = jnp.asarray(binary_img, dtype=jnp.int32)
    if binary_img.ndim != 3:
        raise ValueError(
            f"binary_img must have rank 3 ([B, H, W]), got {binary_img.shape}"
        )
    return jax.vmap(_label_components)(binary_img)


def _label_components(binary_img):
    return jax.lax.cond(
        jnp.sum(binary_img) > 1,
        lambda image: find_components(-image, jnp.asarray(0, jnp.int32)),
        lambda image: image,
        binary_img,
    )


def find_components(label_img, label):
    height, width = label_img.shape
    max_depth = height * width

    def body(index, carry):
        image, next_label = carry
        row = index // width
        col = index % width
        is_component = image[row, col] == -1
        next_label = next_label + jnp.asarray(is_component, image.dtype)
        image = jax.lax.cond(
            is_component,
            lambda value: search(value, next_label, index, max_depth),
            lambda value: value,
            image,
        )
        return image, next_label

    label_img, _ = jax.lax.fori_loop(
        0, max_depth, body, (label_img, jnp.asarray(label, jnp.int32))
    )
    return label_img


def search(label_img, label, coord, max_depth):
    max_depth = int(max_depth)
    stack = jnp.full([max_depth], coord, dtype=jnp.int32)

    def cond(carry):
        _, actual_size, _, iteration = carry
        return (actual_size > 0) & (iteration < max_depth)

    def body(carry):
        image, actual_size, stack, iteration = carry
        actual_size = actual_size - 1
        current = stack[actual_size]
        image, targets = search_neighbors(image, label, current)
        for target in targets:
            stack = stack.at[actual_size].set(target)
            actual_size = actual_size + jnp.asarray(target != -1, jnp.int32)
        return image, actual_size, stack, iteration + 1

    initial = (
        label_img,
        jnp.asarray(1, jnp.int32),
        stack,
        jnp.asarray(0, jnp.int32),
    )
    label_img, _, _, _ = jax.lax.while_loop(cond, body, initial)
    return label_img


def search_neighbors(label_img, label, coord):
    height, width = label_img.shape
    row = coord // width
    col = coord % width
    label_img = label_img.at[row, col].set(label)

    target_row = row + NEIGHBORS_COORDS_V
    target_col = col + NEIGHBORS_COORDS_U
    row_ok = (target_row >= 0) & (target_row < height)
    col_ok = (target_col >= 0) & (target_col < width)
    target_row = target_row * jnp.asarray(row_ok, label_img.dtype)
    target_col = target_col * jnp.asarray(col_ok, label_img.dtype)
    value_ok = label_img[target_row, target_col] == -1
    valid = value_ok & row_ok & col_ok
    targets = target_row * width + target_col
    targets = jnp.where(valid, targets, -1)
    return label_img, targets


def label_segments_by_propagation(
    class_map, ignore_label, max_iterations=-1, xla_bucket_size=256
):
    """Label 4-connected same-class regions with static-shape JAX operations.

    Reaching the iteration cap can split a component but never merges distinct
    components. A non-positive cap uses height + width, as in the TF version.
    """
    class_map = jnp.asarray(class_map, dtype=jnp.int32)
    input_rank = class_map.ndim
    if input_rank == 2:
        class_map = class_map[None]
    elif input_rank != 3:
        raise ValueError(
            f"class_map must have rank 2 ([H, W]) or 3 ([B, H, W]), "
            f"got shape {class_map.shape}"
        )

    height, width = class_map.shape[1:]
    if height == 0 or width == 0:
        raise ValueError("CCL requires non-empty spatial dimensions")
    bucket = int(xla_bucket_size)
    if bucket <= 0:
        raise ValueError("xla_bucket_size must be positive")
    padded_height = (height + bucket - 1) // bucket * bucket
    padded_width = (width + bucket - 1) // bucket * bucket
    padded = jnp.pad(
        class_map,
        ((0, 0), (0, padded_height - height), (0, padded_width - width)),
        constant_values=ignore_label,
    )
    segment_ids = _propagation_xla(
        padded,
        jnp.asarray(ignore_label, jnp.int32),
        jnp.asarray(max_iterations, jnp.int32),
    )
    segment_ids = segment_ids[:, :height, :width]
    if input_rank == 2:
        segment_ids = segment_ids[0]
    return segment_ids


@jax.jit
def _propagation_xla(class_map, ignore_label, max_iterations):
    batch_size, height, width = class_map.shape
    num_pixels = height * width
    max_iterations = jnp.where(
        max_iterations <= 0, height + width, max_iterations
    )
    foreground = class_map != ignore_label
    flat_index = jnp.reshape(
        jnp.arange(num_pixels, dtype=jnp.int32), [1, height, width]
    )
    big = num_pixels
    init_labels = jnp.where(foreground, flat_index, big)

    def cond(carry):
        iteration, _, changed = carry
        return (iteration < max_iterations) & changed

    def body(carry):
        iteration, labels, _ = carry
        padded_labels = jnp.pad(
            labels, ((0, 0), (1, 1), (1, 1)), constant_values=big
        )
        padded_classes = jnp.pad(
            class_map,
            ((0, 0), (1, 1), (1, 1)),
            constant_values=ignore_label,
        )
        neighbor_min = jnp.full([batch_size, height, width], big, jnp.int32)
        for di, dj in NEIGHBOR_OFFSETS:
            shifted_labels = padded_labels[
                :, 1 + di : 1 + di + height, 1 + dj : 1 + dj + width
            ]
            shifted_classes = padded_classes[
                :, 1 + di : 1 + di + height, 1 + dj : 1 + dj + width
            ]
            same_class = shifted_classes == class_map
            neighbor_min = jnp.minimum(
                neighbor_min, jnp.where(same_class, shifted_labels, big)
            )
        new_labels = jnp.minimum(labels, neighbor_min)
        changed = jnp.any(new_labels != labels)
        return iteration + 1, new_labels, changed

    _, labels, _ = jax.lax.while_loop(
        cond,
        body,
        (jnp.asarray(0, jnp.int32), init_labels, jnp.asarray(True)),
    )
    is_root = foreground & (labels == flat_index)
    root_order = jnp.cumsum(
        jnp.reshape(jnp.asarray(is_root, jnp.int32), [batch_size, num_pixels]),
        axis=1,
    )
    gather_index = jnp.minimum(
        jnp.reshape(labels, [batch_size, num_pixels]), num_pixels - 1
    )
    compact = jnp.take_along_axis(root_order, gather_index, axis=1)
    segment_ids = jnp.where(
        jnp.reshape(foreground, [batch_size, num_pixels]),
        compact,
        jnp.zeros_like(compact),
    )
    return jnp.reshape(segment_ids, [batch_size, height, width])
