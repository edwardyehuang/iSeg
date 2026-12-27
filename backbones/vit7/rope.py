import math

import keras
import numpy as np


class RopePositionEmbedding(keras.layers.Layer):
    def __init__(
        self,
        embed_dim,
        num_heads,
        base=100.0,
        min_period=None,
        max_period=None,
        normalize_coords="separate",
        shift_coords=None,
        jitter_coords=None,
        rescale_coords=None,
        seed=None,
        name=None,
    ):
        super().__init__(name=name)
        self._allow_non_tensor_positional_args = True
        if embed_dim % (4 * num_heads) != 0:
            raise ValueError("embed_dim must be divisible by 4 * num_heads")
        both_periods = min_period is not None and max_period is not None
        if (base is None and not both_periods) or (base is not None and both_periods):
            raise ValueError("Use either base or min_period+max_period")
        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.head_dim = embed_dim // num_heads
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords
        self.seed = seed
        self.seed_generator = (
            keras.random.SeedGenerator(seed)
            if any(value is not None for value in (shift_coords, jitter_coords, rescale_coords))
            else None
        )

    def build(self, input_shape):
        size = self.head_dim // 4
        if self.base is not None:
            periods = self.base ** (2 * np.arange(size, dtype=np.float32) / (self.head_dim // 2)
            )
        else:
            ratio = self.max_period / self.min_period
            periods = self.min_period * (ratio ** np.linspace(0, 1, size, dtype=np.float32))
        self.periods = self.add_weight(
            name="periods",
            shape=(size,),
            initializer=keras.initializers.Constant(periods),
            trainable=False,
        )
        super().build(input_shape)

    def call(self, height, width, training=None):
        if self.normalize_coords == "max":
            scale = max(height, width)
        elif self.normalize_coords == "min":
            scale = min(height, width)
        elif self.normalize_coords == "separate":
            scale = None
        else:
            raise ValueError(f"Unknown normalize_coords: {self.normalize_coords}")

        if scale is not None:
            coords_h = keras.ops.arange(0.5, height, dtype="float32") / scale
            coords_w = keras.ops.arange(0.5, width, dtype="float32") / scale
        else:
            coords_h = keras.ops.arange(0.5, height, dtype="float32") / height
            coords_w = keras.ops.arange(0.5, width, dtype="float32") / width

        coords = keras.ops.stack(
            keras.ops.meshgrid(coords_h, coords_w, indexing="ij"), axis=-1
        )
        coords = keras.ops.reshape(coords, (-1, 2))
        coords = 2.0 * coords - 1.0

        if training and self.shift_coords is not None:
            shift = keras.random.uniform(
                (2,), -self.shift_coords, self.shift_coords, seed=self.seed_generator
            )
            coords = coords + shift[None, :]
        if training and self.jitter_coords is not None:
            jitter = keras.random.uniform(
                (2,),
                -math.log(self.jitter_coords),
                math.log(self.jitter_coords),
                seed=self.seed_generator,
            )
            coords = coords * keras.ops.exp(jitter)[None, :]
        if training and self.rescale_coords is not None:
            rescale = keras.random.uniform(
                (1,),
                -math.log(self.rescale_coords),
                math.log(self.rescale_coords),
                seed=self.seed_generator,
            )
            coords = coords * keras.ops.exp(rescale)

        periods = keras.ops.cast(self.periods, coords.dtype)
        angles = 2 * math.pi * coords[:, :, None] / periods[None, None, :]
        angles = keras.ops.reshape(angles, (coords.shape[0], -1))
        angles = keras.ops.tile(angles, (1, 2))
        return keras.ops.sin(angles), keras.ops.cos(angles)


def rotate_half(inputs):
    first, second = keras.ops.split(inputs, 2, axis=-1)
    return keras.ops.concatenate([-second, first], axis=-1)


def apply_rope(inputs, sin, cos):
    return inputs * cos + rotate_half(inputs) * sin
