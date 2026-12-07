# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras
import numpy as np

from iseg.backbones.utils.drop_path import DropPath
from iseg.utils.common import (
    get_tensor_shape,
    resample_absolute_position_embedding,
)


def _normalize_name(name):
    return None if name is None else name.replace("/", ".")


def resize_pos_embed(pos_embed, target_size, num_extra_tokens=1):
    assert len(pos_embed.shape) == 3
    return resample_absolute_position_embedding(
        position_embedding=pos_embed,
        target_size=target_size,
        num_prefix_tokens=num_extra_tokens,
        method="bicubic",
    )


class _PatchEmbed(keras.Model):
    def __init__(self, patch_size, embed_filters, name=None):
        super().__init__(name=_normalize_name(name))
        self.patch_size = patch_size
        self.embed_filters = embed_filters
        self.proj = keras.layers.Conv2D(
            embed_filters,
            kernel_size=patch_size,
            strides=patch_size,
            padding="same",
            name=_normalize_name(f"{self.name}/projection"),
        )

    def call(self, inputs):
        return self.proj(inputs)


class MLPBlock(keras.Model):
    def __init__(
        self,
        filters,
        dropout_rate=0.0,
        activation="gelu",
        name=None,
    ):
        super().__init__(name=_normalize_name(name))
        self.filters = filters
        self.dropout_rate = dropout_rate
        self.activation = keras.activations.get(activation)

    def build(self, input_shape):
        self.dense0 = keras.layers.Dense(
            self.filters,
            activation=self.activation,
            kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=self.trainable,
            name=_normalize_name(f"{self.name}/dense0"),
        )
        self.dense0_dropout = keras.layers.Dropout(self.dropout_rate)
        self.dense1 = keras.layers.Dense(
            input_shape[-1],
            kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=self.trainable,
            name=_normalize_name(f"{self.name}/dense1"),
        )
        self.dense1_dropout = keras.layers.Dropout(
            self.dropout_rate, name="dense1_dropout"
        )
        super().build(input_shape)

    def call(self, inputs, training=None):
        x = self.dense0(inputs)
        x = self.dense0_dropout(x, training=training)
        x = self.dense1(x)
        x = self.dense1_dropout(x, training=training)
        return x


class TransformerBlock(keras.Model):
    def __init__(
        self,
        mlp_filters=4096,
        num_heads=16,
        dropout_rate=0.1,
        drop_path_rate=0.0,
        name=None,
    ):
        super().__init__(name=_normalize_name(name))
        self.num_head = num_heads
        self.mlp_filters = mlp_filters
        self.dropout_rate = dropout_rate
        self.drop_path_rate = drop_path_rate
        self.drop_path = DropPath(drop_path_rate)

    def build(self, input_shape):
        channels = input_shape[-1]
        self.attention_norm = keras.layers.LayerNormalization(
            epsilon=1e-6,
            trainable=self.trainable,
            name=_normalize_name(f"{self.name}/ln1"),
        )
        self.attention = keras.layers.MultiHeadAttention(
            num_heads=self.num_head,
            key_dim=channels // self.num_head,
            dropout=self.dropout_rate,
            trainable=self.trainable,
            name=_normalize_name(f"{self.name}/attn"),
        )
        self.attention.build(input_shape, input_shape)
        self.attention.trainable = self.trainable
        self.mlp_norm = keras.layers.LayerNormalization(
            epsilon=1e-6,
            trainable=self.trainable,
            name=_normalize_name(f"{self.name}/ln2"),
        )
        self.mlp = MLPBlock(
            self.mlp_filters,
            self.dropout_rate,
            name=_normalize_name(f"{self.name}/ffn"),
        )
        self.mlp.trainable = self.trainable
        super().build(input_shape)

    def call(self, inputs, training=None):
        if isinstance(training, int):
            training = bool(training)

        x = self.attention_norm(inputs)
        x = self.attention(x, x, training=training)
        if self.drop_path_rate != 0.0 and training:
            x = self.drop_path(x, training=training)
        x = identity = x + keras.ops.cast(inputs, x.dtype)

        x = self.mlp_norm(x)
        x = self.mlp(x, training=training)
        if self.drop_path_rate != 0.0 and training:
            x = self.drop_path(x, training=training)
        return x + keras.ops.cast(identity, x.dtype)


class VisionTransformer(keras.Model):
    def __init__(
        self,
        patch_size,
        num_layer,
        num_head,
        filters=768,
        mlp_filters=4096,
        dropout_rate=0.0,
        drop_path_rate=0.1,
        use_class_token=True,
        pretrain_size=224,
        return_endpoints=False,
        name=None,
    ):
        super().__init__(name=_normalize_name(name))
        self.patch_size = patch_size
        self.num_layer = num_layer
        self.num_head = num_head
        self.filters = filters
        self.mlp_filters = mlp_filters
        self.dropout_rate = dropout_rate
        self.drop_path_rate = drop_path_rate
        self.use_class_token = use_class_token
        self.pretrain_size = pretrain_size
        self.return_endpoints = return_endpoints

    def build(self, input_shape):
        self.patch_encoder = _PatchEmbed(
            patch_size=(self.patch_size, self.patch_size),
            embed_filters=self.filters,
            name=f"{self.name}/patch_embed",
        )
        num_patches_axis = self.pretrain_size // self.patch_size
        self.num_patches = num_patches_axis**2
        self.extra_patches = 1 if self.use_class_token else 0
        self.class_token = None
        if self.use_class_token:
            self.class_token = self.add_weight(
                name="class_token",
                shape=[1, 1, self.filters],
                initializer=keras.initializers.Zeros(),
                trainable=True,
            )
        self.position_embedding = self.add_weight(
            name="pos_embed",
            shape=[1, self.num_patches + self.extra_patches, self.filters],
            initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True,
        )
        self.position_embedding_dropout = keras.layers.Dropout(
            rate=self.dropout_rate, name="position_embedding_dropout"
        )

        drop_path_rates = np.linspace(0.0, self.drop_path_rate, self.num_layer)
        self.blocks = []
        for i in range(self.num_layer):
            self.blocks.append(
                TransformerBlock(
                    self.mlp_filters,
                    num_heads=self.num_head,
                    dropout_rate=self.dropout_rate,
                    drop_path_rate=float(drop_path_rates[i]),
                    name=f"{self.name}/layers/{i}",
                )
            )
        super().build(input_shape)

    def call(self, inputs, training=None):
        x = self.patch_encoder(inputs)
        batch_size, height, width, channels = get_tensor_shape(x)
        x = keras.ops.reshape(x, [batch_size, height * width, channels])

        if self.use_class_token:
            class_token = keras.ops.cast(self.class_token, x.dtype)
            class_token = keras.ops.broadcast_to(
                class_token, [batch_size, 1, channels]
            )
            x = keras.ops.concatenate([class_token, x], axis=1)

        position_embedding = resize_pos_embed(
            pos_embed=self.position_embedding,
            target_size=(height, width),
            num_extra_tokens=self.extra_patches,
        )
        position_embedding = keras.ops.cast(position_embedding, x.dtype)
        x = x + position_embedding
        x = self.position_embedding_dropout(x, training=training)

        for block in self.blocks:
            x = block(x, training=training)

        if self.use_class_token:
            x = x[:, self.extra_patches :]
        x = keras.ops.reshape(x, [batch_size, height, width, channels])
        if self.return_endpoints:
            return [x]
        return x


def ViT16L(return_endpoints=False):
    return VisionTransformer(
        patch_size=16,
        num_layer=24,
        num_head=16,
        filters=1024,
        mlp_filters=4096,
        pretrain_size=384,
        use_class_token=True,
        return_endpoints=return_endpoints,
        name="ViT-L_16",
    )


def ViT16B(return_endpoints=False):
    return VisionTransformer(
        patch_size=16,
        num_layer=12,
        num_head=12,
        filters=768,
        mlp_filters=3072,
        pretrain_size=384,
        use_class_token=True,
        return_endpoints=return_endpoints,
        name="ViT-B_16",
    )


def ViT16S(return_endpoints=False):
    return VisionTransformer(
        patch_size=16,
        num_layer=12,
        num_head=6,
        filters=384,
        mlp_filters=1536,
        pretrain_size=384,
        use_class_token=True,
        return_endpoints=return_endpoints,
        name="ViT-S_16",
    )


def ViT16B_SAM(return_endpoints=False):
    return VisionTransformer(
        patch_size=16,
        num_layer=12,
        num_head=12,
        filters=768,
        mlp_filters=3072,
        pretrain_size=1024,
        use_class_token=False,
        return_endpoints=return_endpoints,
        name="ViT-B_16",
    )
