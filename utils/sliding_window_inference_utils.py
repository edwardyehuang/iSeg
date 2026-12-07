def get_sliding_start_indexs(length, crop_length):
    length = int(length)
    crop_length = int(crop_length)
    return _get_sliding_start_indexs_py(length, crop_length, 2.0 / 3.0)


def _get_sliding_start_indexs_py(length, crop_length, stride_rate):
    stride = int(stride_rate * crop_length)
    if stride <= 0:
        raise ValueError("The sliding-window stride must be positive")

    times = (length - crop_length) // stride + 1
    has_trailing_window = length - (times - 1) * stride > crop_length
    cropped_indexs = [stride * i for i in range(times)]

    if has_trailing_window:
        cropped_indexs.append(length - crop_length)

    return cropped_indexs


def _get_sliding_start_indexs_graph(length, crop_length, stride_rate):
    return _get_sliding_start_indexs_py(length, crop_length, stride_rate)
