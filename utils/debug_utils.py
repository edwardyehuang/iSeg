def assert_scalar(tensor, message=None):
    shape = getattr(tensor, "shape", None)
    if shape is None:
        raise ValueError(message or "Expected a scalar tensor, but its rank is unknown")
    if len(shape) != 0:
        raise ValueError(message or f"Expected a scalar tensor, received shape {shape}")
    return tensor
