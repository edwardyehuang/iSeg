import keras


def moments(x, axes, keepdims=False, synchronized=False):
    del synchronized
    original_dtype = keras.backend.standardize_dtype(x.dtype)
    compute_dtype = (
        "float32" if original_dtype in ("float16", "bfloat16") else original_dtype
    )
    y = keras.ops.cast(x, compute_dtype)
    mean, variance = _compute_moments(y, axes, keepdims)
    if compute_dtype != original_dtype:
        mean = keras.ops.clip(mean, -65504.0, 65504.0)
        variance = keras.ops.clip(variance, -65504.0, 65504.0)
        mean = keras.ops.cast(mean, original_dtype)
        variance = keras.ops.cast(variance, original_dtype)
    return mean, variance


def _compute_moments(x, axes, keepdims):
    mean = keras.ops.mean(x, axis=axes, keepdims=True)
    variance = keras.ops.mean(
        keras.ops.square(x - keras.ops.stop_gradient(mean)),
        axis=axes,
        keepdims=True,
    )
    if not keepdims:
        mean = keras.ops.squeeze(mean, axis=axes)
        variance = keras.ops.squeeze(variance, axis=axes)
    return mean, variance


class BatchNormalization_Patch(keras.layers.BatchNormalization):
    def __init__(self, *args, **kwargs):
        synchronized = kwargs.pop("synchronized", False)
        super().__init__(*args, synchronized=False, **kwargs)
        self.synchronized = synchronized

    def _moments(self, inputs, mask):
        if mask is None:
            return moments(
                inputs,
                axes=self._reduction_axes,
                synchronized=self.synchronized,
            )

        mask_weights = keras.ops.cast(mask, inputs.dtype)
        mask_weights = keras.ops.expand_dims(mask_weights, axis=-1)
        weighted_inputs = mask_weights * inputs
        weighted_input_sum = keras.ops.sum(
            weighted_inputs,
            self._reduction_axes,
            keepdims=True,
        )
        sum_of_weights = keras.ops.sum(
            mask_weights,
            self._reduction_axes,
            keepdims=True,
        )
        denominator = sum_of_weights + keras.config.epsilon()
        mean = weighted_input_sum / denominator
        difference = weighted_inputs - mean
        variance = keras.ops.sum(
            mask_weights * keras.ops.square(difference),
            self._reduction_axes,
            keepdims=True,
        ) / denominator
        axes = tuple(range(len(mean.shape)))
        return keras.ops.squeeze(mean, axis=axes), keras.ops.squeeze(
            variance, axis=axes
        )
