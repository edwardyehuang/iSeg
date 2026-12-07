import keras


def learning_rate_for_variable(learning_rate, variable):
    learning_rate = keras.ops.cast(learning_rate, variable.dtype)
    multiplier = getattr(variable, "lr_multiplier", 1.0)
    return learning_rate * keras.ops.cast(multiplier, variable.dtype)


def replace_nan_gradients(grads):
    return [
        None if grad is None else keras.ops.where(
            keras.ops.isnan(grad), keras.ops.cast(0.0, grad.dtype), grad
        )
        for grad in grads
    ]
