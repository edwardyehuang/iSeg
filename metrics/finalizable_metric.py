# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


class FinalizableMetric(keras.metrics.Metric):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._finalize_requested = self.add_weight(
            name="finalize_requested",
            shape=(),
            initializer="zeros",
            dtype="bool",
        )

    @property
    def finalize_requested(self):
        return self._finalize_requested.value

    def request_finalize(self):
        self._finalize_requested.assign(True)

    def reset_state(self):
        for variable in self.variables:
            variable.assign(keras.ops.zeros_like(variable.value))

    def reset_states(self):
        self.reset_state()
