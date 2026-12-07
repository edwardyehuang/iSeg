from functools import partial

import jax
import numpy as np

__check_level = -1


def _check_finite(value, message):
    if not np.all(np.isfinite(value)):
        raise ValueError(message)


def check_numerics(tensor, message, level=1, name=None):
    del name
    if __check_level < 0 or __check_level >= level:
        jax.debug.callback(partial(_check_finite, message=message), tensor)
    return tensor


def set_check_numerics_level(level):
    global __check_level
    __check_level = level
