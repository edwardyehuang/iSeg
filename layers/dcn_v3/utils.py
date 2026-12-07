# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import keras


def get_reference_points(
    spatial_shapes,
    kernel_h,
    kernel_w,
    dilation_h,
    dilation_w,
    stride_h=1,
    stride_w=1,
    dtype="float32",
):
    _, height, width, _ = spatial_shapes
    if height is None or width is None:
        raise ValueError("DCNv3 requires static spatial dimensions")

    height_out = (height - (dilation_h * (kernel_h - 1) + 1)) // stride_h + 1
    width_out = (width - (dilation_w * (kernel_w - 1) + 1)) // stride_w + 1
    y_start = (dilation_h * (kernel_h - 1)) // 2 + 0.5
    y_end = y_start + (height_out - 1) * stride_h
    x_start = (dilation_w * (kernel_w - 1)) // 2 + 0.5
    x_end = x_start + (width_out - 1) * stride_w

    y = keras.ops.linspace(y_start, y_end, height_out)
    x = keras.ops.linspace(x_start, x_end, width_out)
    ref_y, ref_x = keras.ops.meshgrid(y, x, indexing="ij")
    ref_y = keras.ops.cast(ref_y, dtype) / keras.ops.cast(height, dtype)
    ref_x = keras.ops.cast(ref_x, dtype) / keras.ops.cast(width, dtype)
    ref = keras.ops.stack([ref_y, ref_x], axis=-1)
    return keras.ops.reshape(ref, [1, height_out, width_out, 1, 2])


def generate_dilation_grids(
    spatial_shapes,
    kernel_h,
    kernel_w,
    dilation_h,
    dilation_w,
    group,
    dtype="float32",
):
    _, height, width, _ = spatial_shapes
    if height is None or width is None:
        raise ValueError("DCNv3 requires static spatial dimensions")

    x_start = -((dilation_w * (kernel_w - 1)) // 2)
    y_start = -((dilation_h * (kernel_h - 1)) // 2)
    x = keras.ops.linspace(
        x_start, x_start + (kernel_w - 1) * dilation_w, kernel_w
    )
    y = keras.ops.linspace(
        y_start, y_start + (kernel_h - 1) * dilation_h, kernel_h
    )
    x, y = keras.ops.meshgrid(x, y, indexing="ij")
    x = keras.ops.cast(x, dtype) / keras.ops.cast(width, dtype)
    y = keras.ops.cast(y, dtype) / keras.ops.cast(height, dtype)

    grid = keras.ops.stack([x, y], axis=-1)
    grid = keras.ops.reshape(grid, [-1, 1, 2])
    grid = keras.ops.tile(grid, [1, group, 1])
    grid = keras.ops.transpose(grid, [1, 0, 2])
    return keras.ops.reshape(
        grid, [1, 1, 1, group * kernel_h * kernel_w, 2]
    )


def dcnv3_bilinear_sampler(img, grid, mask):
    dtype = img.dtype
    batch_size, height, width, channels = img.shape
    kernel_size, grid_batch, num_points = grid.shape[:3]
    if batch_size is None or height is None or width is None or channels is None:
        raise ValueError("DCNv3 sampling requires static input dimensions")
    if grid_batch != batch_size:
        raise ValueError(
            f"Grid batch ({grid_batch}) must match image batch ({batch_size})"
        )

    x = keras.ops.cast(grid[..., 0], dtype)
    y = keras.ops.cast(grid[..., 1], dtype)
    x = 0.5 * (x + 1.0) * keras.ops.cast(width - 2, dtype)
    y = 0.5 * (y + 1.0) * keras.ops.cast(height - 2, dtype)

    x0 = keras.ops.floor(x)
    y0 = keras.ops.floor(y)
    x1 = x0 + 1.0
    y1 = y0 + 1.0
    dx0 = x - x0
    dy0 = y - y0
    dx1 = x1 - x
    dy1 = y1 - y
    deltas = [dx1 * dy1, dx1 * dy0, dx0 * dy1, dx0 * dy0]
    all_x = [x0, x0, x1, x1]
    all_y = [y0, y1, y0, y1]

    image_flat = keras.ops.reshape(img, [batch_size * height * width, channels])
    batch_index = keras.ops.arange(batch_size, dtype="int32")[None, :, None]
    output = keras.ops.zeros(
        [batch_size, num_points, channels], dtype=dtype
    )

    for point in range(kernel_size):
        point_output = keras.ops.zeros_like(output)
        point_mask = keras.ops.reshape(
            mask[point], [batch_size, num_points, 1]
        )
        for corner in range(4):
            ix = keras.ops.clip(all_x[corner][point], 0, width - 1)
            iy = keras.ops.clip(all_y[corner][point], 0, height - 1)
            indices = (
                keras.ops.cast(iy, "int32") * width
                + keras.ops.cast(ix, "int32")
                + batch_index * (height * width)
            )
            pixels = keras.ops.take(image_flat, indices, axis=0)
            weight = deltas[corner][point][..., None]
            point_output = point_output + pixels * weight
        output = output + point_output * point_mask

    return output
