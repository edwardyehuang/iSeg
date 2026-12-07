# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import keras

from iseg.layers.dcn_v3.utils import (
    dcnv3_bilinear_sampler,
    generate_dilation_grids,
    get_reference_points,
)


def dcnv3_op(
    x,
    offset,
    mask,
    kernel_size,
    strides,
    padding,
    dilation_rate,
    groups,
    group_channels,
    offset_scale,
):
    if not isinstance(padding, str):
        raise TypeError("padding must be a string in 'SAME' or 'VALID'")
    padding = padding.upper()
    if padding == "SAME":
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
    elif padding == "VALID":
        padding = (0, 0)
    else:
        raise ValueError("padding must be 'SAME' or 'VALID'")

    pad_h, pad_w = padding
    kernel_h, kernel_w = kernel_size
    dilation_h, dilation_w = dilation_rate
    stride_h, stride_w = strides
    x = keras.ops.pad(
        x, ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0))
    )

    batch_size, height_in, width_in, channels = x.shape
    _, height_out, width_out, _ = offset.shape
    if any(
        dim is None
        for dim in (
            batch_size,
            height_in,
            width_in,
            channels,
            height_out,
            width_out,
        )
    ):
        raise ValueError("dcnv3_op requires static input and offset shapes")
    if channels != groups * group_channels:
        raise ValueError(
            f"Projected channels ({channels}) must equal groups * group_channels "
            f"({groups * group_channels})"
        )

    input_shape = (batch_size, height_in, width_in, channels)
    ref = get_reference_points(
        spatial_shapes=input_shape,
        kernel_h=kernel_h,
        kernel_w=kernel_w,
        dilation_h=dilation_h,
        dilation_w=dilation_w,
        stride_h=stride_h,
        stride_w=stride_w,
        dtype=x.dtype,
    )
    grid = generate_dilation_grids(
        spatial_shapes=input_shape,
        kernel_h=kernel_h,
        kernel_w=kernel_w,
        dilation_h=dilation_h,
        dilation_w=dilation_w,
        group=groups,
        dtype=x.dtype,
    )

    num_points = kernel_h * kernel_w
    spatial_norm = keras.ops.stack([width_in, height_in], axis=0)
    spatial_norm = keras.ops.reshape(spatial_norm, [1, 1, 1, 2])
    spatial_norm = keras.ops.tile(
        spatial_norm, [1, 1, 1, groups * num_points]
    )
    spatial_norm = keras.ops.cast(spatial_norm, x.dtype)

    sampling_locations = ref + grid * offset_scale
    sampling_locations = keras.ops.reshape(
        sampling_locations,
        [1, height_out, width_out, groups * num_points * 2],
    )
    sampling_locations = (
        sampling_locations + offset * offset_scale / spatial_norm
    )
    sampling_grids = 2 * sampling_locations - 1

    x = keras.ops.reshape(
        x, [batch_size, height_in, width_in, groups, group_channels]
    )
    x = keras.ops.transpose(x, [0, 3, 1, 2, 4])
    x = keras.ops.reshape(
        x,
        [batch_size * groups, height_in, width_in, group_channels],
    )
    sampling_grids = keras.ops.reshape(
        sampling_grids,
        [
            batch_size,
            height_out * width_out,
            groups,
            num_points,
            2,
        ],
    )
    sampling_grids = keras.ops.transpose(sampling_grids, [3, 0, 2, 1, 4])
    sampling_grids = keras.ops.reshape(
        sampling_grids,
        [
            num_points,
            batch_size * groups,
            height_out * width_out,
            2,
        ],
    )
    mask = keras.ops.reshape(
        mask, [batch_size, height_out * width_out, groups, num_points]
    )
    mask = keras.ops.transpose(mask, [3, 0, 2, 1])
    mask = keras.ops.reshape(
        mask,
        [num_points, batch_size * groups, height_out * width_out, 1],
    )

    output = dcnv3_bilinear_sampler(x, sampling_grids, mask)
    output = keras.ops.reshape(
        output,
        [batch_size, groups, height_out, width_out, group_channels],
    )
    output = keras.ops.transpose(output, [0, 2, 3, 1, 4])
    return keras.ops.reshape(
        output,
        [batch_size, height_out, width_out, groups * group_channels],
    )
