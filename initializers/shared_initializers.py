# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


class SharedInitializer(keras.initializers.Initializer):
    def __init__(self, initializer, transpose_perm=None):
        self._initializer = initializer
        self._value = None
        self._transpose_perm = transpose_perm

    def __call__(self, shape, dtype=None, **kwargs):
        if self._value is None:
            self._value = self._initializer(shape, dtype, **kwargs)
        value = self._value
        if self._transpose_perm:
            value = keras.ops.transpose(value, self._transpose_perm)
        return value

    def transpose(self, perm=None):
        return SharedInitializer(self, transpose_perm=perm)
