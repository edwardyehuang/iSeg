# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


class SimpleHolder:
    def __init__(self, distribute_strategy=None, seed=0):
        self.distribute_strategy = distribute_strategy
        self.seed = seed

    def call(self, inputs):
        noise = keras.random.uniform(
            keras.ops.shape(inputs),
            dtype=inputs.dtype,
            seed=self.seed,
        )
        return inputs * noise

    def data_generator(self):
        return keras.random.uniform(
            shape=(16, 32, 32, 3),
            seed=self.seed,
        )

    def __call__(self, inputs):
        if self.distribute_strategy is None:
            return self.call(inputs)
        with self.distribute_strategy.scope():
            return self.call(inputs)
