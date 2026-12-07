import keras


def drop_path(inputs, drop_prob, training, seed_generator):
    if not training or drop_prob == 0.0:
        return inputs

    keep_prob = 1.0 - drop_prob
    shape = [keras.ops.shape(inputs)[0]] + [1] * (len(inputs.shape) - 1)
    random_tensor = keras.random.uniform(
        shape,
        dtype=inputs.dtype,
        seed=seed_generator,
    )
    binary_tensor = keras.ops.floor(keep_prob + random_tensor)
    return inputs * binary_tensor / keep_prob


class DropPath(keras.layers.Layer):
    def __init__(self, drop_prob=0.0, seed=None, name=None):
        super().__init__(name=name)
        self.drop_prob = drop_prob
        self.seed_generator = keras.random.SeedGenerator(seed)

    def call(self, inputs, training=None):
        return drop_path(
            inputs,
            self.drop_prob,
            training,
            self.seed_generator,
        )
