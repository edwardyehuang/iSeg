import jax


def scale_grads(x, scale_rate=1.0):
    @jax.custom_vjp
    def scale_grads_func(value):
        return value

    def forward(value):
        return value, None

    def backward(_, upstream):
        scale = jax.numpy.asarray(scale_rate, dtype=upstream.dtype)
        return (upstream * scale,)

    scale_grads_func.defvjp(forward, backward)
    return scale_grads_func(x)
