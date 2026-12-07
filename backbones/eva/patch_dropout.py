# ====================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ====================================================================

import keras


class PatchDropout(keras.layers.Layer):
    def __init__(
        self,
        prob=0.5,
        num_prefix_tokens=1,
        ordered=True,
        return_indices=False,
        seed=None,
        name=None,
    ):
        super().__init__(name=name)
        assert 0 <= prob <= 1

        self.prob = prob
        self.num_prefix_tokens = num_prefix_tokens
        self.ordered = ordered
        self.return_indices = return_indices
        self.seed_generator = keras.random.SeedGenerator(seed)

    def call(self, inputs, training=None):
        if not training or self.prob == 0.0:
            if self.return_indices:
                return inputs, None
            return inputs

        if self.num_prefix_tokens > 0:
            prefix_tokens = inputs[:, : self.num_prefix_tokens, ...]
            x = inputs[:, self.num_prefix_tokens :, ...]
        else:
            prefix_tokens = None
            x = inputs

        batch_size, num_patches, channels = x.shape
        num_keep = max(1, int(num_patches * (1.0 - self.prob)))
        rand = keras.random.normal(
            (batch_size, num_patches),
            seed=self.seed_generator,
        )
        indices = keras.ops.argsort(rand, axis=-1)
        keep_indices = indices[:, :num_keep]
        if self.ordered:
            keep_indices = keras.ops.sort(keep_indices, axis=-1)

        gather_indices = keras.ops.broadcast_to(
            keras.ops.expand_dims(keep_indices, axis=-1),
            (batch_size, num_keep, channels),
        )
        x = keras.ops.take_along_axis(x, gather_indices, axis=1)

        if prefix_tokens is not None:
            x = keras.ops.concatenate([prefix_tokens, x], axis=1)
        if self.return_indices:
            return x, keep_indices
        return x
