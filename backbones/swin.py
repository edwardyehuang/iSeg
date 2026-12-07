# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

# Size free for inputs to support tasks like Image Segmentation

import keras
import numpy as np

from iseg.backbones.utils.drop_path import DropPath
from iseg.utils.slash_utils import replace_slash as _N


class Mlp(keras.Model):
    def __init__(self, in_features, hidden_features=None, out_features=None, dropout_rate=0.0, name=None):
        super().__init__(name=_N(name))

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = keras.layers.Dense(hidden_features, name=_N(f"{name}/fc1"))
        self.fc2 = keras.layers.Dense(out_features, name=_N(f"{name}/fc2"))
        self.dropout = keras.layers.Dropout(dropout_rate, name=_N(f"{name}/dropout"))

    def call(self, inputs, training=None):

        x = self.fc1(inputs)
        x = keras.activations.gelu(x)
        x = self.dropout(x, training=training)
        x = self.fc2(x)
        x = self.dropout(x, training=training)

        return x


def window_partition(x, window_size):

    _, height, width, channels = x.shape
    x = keras.ops.reshape(
        x, [-1, height // window_size, window_size, width // window_size, window_size, channels]
    )
    x = keras.ops.transpose(x, [0, 1, 3, 2, 4, 5])
    return keras.ops.reshape(x, [-1, window_size, window_size, channels])


def window_reverse(windows, window_size, height, width, channels):

    x = keras.ops.reshape(
        windows, [-1, height // window_size, width // window_size, window_size, window_size, channels]
    )
    x = keras.ops.transpose(x, [0, 1, 3, 2, 4, 5])
    return keras.ops.reshape(x, [-1, height, width, channels])


class WindowAttention(keras.Model):
    def __init__(
        self, filters, window_size, num_heads, use_qkv_bias=True, qk_scale=None, attn_drop=0.0, proj_drop=0.0, name=None
    ):
        super().__init__(name=_N(name))

        self.filters = filters
        self.window_size = window_size
        self.num_heads = num_heads
        head_filters = filters // num_heads
        self.scale = qk_scale or head_filters ** -0.5
        self.use_qkv_bias = use_qkv_bias
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop

    def build(self, input_shape):

        self.relative_position_bias_table = self.add_weight(
            name="relative_position_bias_table",
            shape=((2 * self.window_size[0] - 1) * (2 * self.window_size[1] - 1), self.num_heads),
            initializer="zeros",
            trainable=True,
        )

        coords_h = np.arange(self.window_size[0])
        coords_w = np.arange(self.window_size[1])
        coords = np.stack(np.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = coords.reshape(2, -1)

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.transpose([1, 2, 0])
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1).astype("int32")

        self.relative_position_index = self.add_weight(
            name="relative_position_index",
            shape=relative_position_index.shape,
            initializer=keras.initializers.Constant(relative_position_index),
            trainable=False,
            dtype="int32",
        )

        self.qkv = keras.layers.Dense(self.filters * 3, use_bias=self.use_qkv_bias, name=_N(f"{self.name}/qkv"))
        self.attention_dropout = keras.layers.Dropout(self.attn_drop, name=_N(f"{self.name}/attention_dropout"))
        self.project = keras.layers.Dense(self.filters, name=_N(f"{self.name}/proj"))
        self.project_dropout = keras.layers.Dropout(self.proj_drop, name=_N(f"{self.name}/project_dropout"))

        super().build(input_shape)

    def call(self, x, attention_mask=None, training=None):

        _, N, C = x.shape

        qkv = self.qkv(x)
        qkv = keras.ops.reshape(qkv, [-1, N, 3, self.num_heads, C // self.num_heads])
        qkv = keras.ops.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = keras.ops.matmul(q, keras.ops.transpose(k, [0, 1, 3, 2]))

        relative_position_bias = keras.ops.take(
            self.relative_position_bias_table,
            keras.ops.reshape(self.relative_position_index, [-1]),
            axis=0,
        )
        relative_position_bias = keras.ops.reshape(
            relative_position_bias,
            [self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1],
        )
        relative_position_bias = keras.ops.transpose(relative_position_bias, [2, 0, 1])
        relative_position_bias = keras.ops.cast(relative_position_bias, attn.dtype)
        attn = attn + keras.ops.expand_dims(relative_position_bias, axis=0)

        if attention_mask is not None:
            nW = attention_mask.shape[0]
            attn = keras.ops.reshape(attn, [-1, nW, self.num_heads, N, N])
            mask = keras.ops.expand_dims(keras.ops.expand_dims(attention_mask, axis=1), axis=0)
            attn = attn + keras.ops.cast(mask, attn.dtype)
            attn = keras.ops.reshape(attn, [-1, self.num_heads, N, N])

        attn = keras.ops.softmax(attn, axis=-1)
        attn = self.attention_dropout(attn, training=training)

        x = keras.ops.transpose(keras.ops.matmul(attn, v), [0, 2, 1, 3])
        x = keras.ops.reshape(x, [-1, N, C])
        x = self.project(x)
        return self.project_dropout(x, training=training)


class SwinTransformerBlock(keras.Model):
    def __init__(
        self,
        filters,
        num_heads,
        window_size=7,
        shift_size=0,
        mlp_ratio=4.0,
        use_qkv_bias=True,
        qk_scale=None,
        dropout_rate=0.0,
        attention_dropout_rate=0.0,
        drop_path_prob=0.0,
        norm_layer=keras.layers.LayerNormalization,
        name=None,
    ):
        super().__init__(name=_N(name))

        self.dim = filters
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(epsilon=1e-5, name=_N(f"{name}/norm1"))
        self.attention = WindowAttention(
            filters,
            window_size=(self.window_size, self.window_size),
            num_heads=num_heads,
            use_qkv_bias=use_qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attention_dropout_rate,
            proj_drop=dropout_rate,
            name=_N(f"{name}/attn"),
        )
        self.drop_path = DropPath(drop_path_prob if drop_path_prob > 0.0 else 0.0)
        self.norm2 = norm_layer(epsilon=1e-5, name=_N(f"{name}/norm2"))
        self.mlp = Mlp(
            in_features=filters,
            hidden_features=int(filters * mlp_ratio),
            dropout_rate=dropout_rate,
            name=_N(f"{name}/mlp"),
        )

    def get_pad_values(self, h, w):
        pad_h = (self.window_size - h % self.window_size) % self.window_size
        pad_w = (self.window_size - w % self.window_size) % self.window_size
        return pad_h, pad_w

    def call(self, inputs, attention_mask=None, training=None):

        input_height, input_width, channels = inputs.shape[1:]
        shortcut = keras.ops.reshape(inputs, [-1, input_height * input_width, channels])

        x = self.norm1(inputs)
        pad_h, pad_w = self.get_pad_values(input_height, input_width)
        x = keras.ops.pad(x, [[0, 0], [0, pad_h], [0, pad_w], [0, 0]])
        input_height_padded = input_height + pad_h
        input_width_padded = input_width + pad_w

        if self.shift_size > 0:
            shifted_x = keras.ops.roll(x, [-self.shift_size, -self.shift_size], axis=[1, 2])
            attn_mask = attention_mask
        else:
            shifted_x = x
            attn_mask = None

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = keras.ops.reshape(x_windows, [-1, self.window_size * self.window_size, channels])
        attn_windows = self.attention(x_windows, attention_mask=attn_mask, training=training)
        attn_windows = keras.ops.reshape(attn_windows, [-1, self.window_size, self.window_size, channels])
        shifted_x = window_reverse(
            attn_windows, self.window_size, input_height_padded, input_width_padded, channels
        )

        if self.shift_size > 0:
            x = keras.ops.roll(shifted_x, [self.shift_size, self.shift_size], axis=[1, 2])
        else:
            x = shifted_x

        x = x[:, :input_height, :input_width, :]
        x = keras.ops.reshape(x, [-1, input_height * input_width, channels])
        shortcut = keras.ops.cast(shortcut, x.dtype)

        x = shortcut + self.drop_path(x, training=training)
        x = x + self.drop_path(self.mlp(self.norm2(x), training=training), training=training)

        return keras.ops.reshape(x, [-1, input_height, input_width, channels])


class PatchMerging(keras.Model):
    def __init__(self, filters, norm_layer=keras.layers.LayerNormalization, name=None):
        super().__init__(name=_N(name))

        self.filters = filters
        self.reduction = keras.layers.Dense(2 * filters, use_bias=False, name=_N(f"{name}/reduction"))
        self.norm = norm_layer(epsilon=1e-5, name=_N(f"{name}/norm"))

    def call(self, inputs, training=None):

        input_height, input_width, channels = inputs.shape[1:]
        x = keras.ops.pad(inputs, [[0, 0], [0, input_height % 2], [0, input_width % 2], [0, 0]])
        input_height = input_height + input_height % 2
        input_width = input_width + input_width % 2

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]

        x = keras.ops.concatenate([x0, x1, x2, x3], axis=-1)
        x = keras.ops.reshape(x, [-1, (input_height // 2) * (input_width // 2), 4 * channels])
        x = self.norm(x)
        x = self.reduction(x)

        return keras.ops.reshape(x, [-1, input_height // 2, input_width // 2, x.shape[-1]])


class BasicLayer(keras.Model):
    def __init__(
        self,
        filters,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path_prob=0.0,
        norm_layer=keras.layers.LayerNormalization,
        downsample=None,
        name=None,
    ):
        super().__init__(name=_N(name))

        self.filters = filters
        self.depth = depth
        self.shift_size = window_size // 2
        self.window_size = window_size
        self.blocks = []

        for i in range(depth):
            block = SwinTransformerBlock(
                filters=filters,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else self.shift_size,
                mlp_ratio=mlp_ratio,
                use_qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                dropout_rate=drop,
                attention_dropout_rate=attn_drop,
                drop_path_prob=drop_path_prob[i] if isinstance(drop_path_prob, (list, np.ndarray)) else drop_path_prob,
                norm_layer=norm_layer,
                name=_N(f"{name}/blocks/{i}"),
            )
            self.blocks.append(block)

        if downsample is not None:
            self.downsample = downsample(filters=filters, norm_layer=norm_layer, name=_N(f"{name}/downsample"))
        else:
            self.downsample = None

    def generate_attention_mask(self, input_height, input_width, window_size, shift_size):

        Hp = ((input_height + window_size - 1) // window_size) * window_size
        Wp = ((input_width + window_size - 1) // window_size) * window_size
        h_lens = [Hp - window_size, window_size - shift_size, shift_size]
        w_lens = [Wp - window_size, window_size - shift_size, shift_size]

        image_mask = np.zeros((1, Hp, Wp, 1), dtype="float32")
        count = 0
        y = 0
        for h in h_lens:
            x = 0
            for w in w_lens:
                image_mask[:, y : y + h, x : x + w, :] = count
                count += 1
                x += w
            y += h

        mask_windows = window_partition(keras.ops.convert_to_tensor(image_mask), window_size)
        mask_windows = keras.ops.reshape(mask_windows, [-1, window_size * window_size])
        attn_mask = keras.ops.expand_dims(mask_windows, axis=1) - keras.ops.expand_dims(mask_windows, axis=2)
        return keras.ops.where(attn_mask != 0, -100.0, 0.0)

    def call(self, inputs, training=None):

        x = inputs
        input_height, input_width = inputs.shape[1:3]
        attn_mask = self.generate_attention_mask(input_height, input_width, self.window_size, self.shift_size)

        for block in self.blocks:
            x = block(x, attention_mask=attn_mask, training=training)

        before_downsample = x

        if self.downsample is not None:
            x = self.downsample(x, training=training)

        return x, before_downsample


class PatchEmbed(keras.Model):
    def __init__(self, patch_size=(4, 4), in_channels=3, embed_filters=96, norm_layer=None, name=None):
        super().__init__(name=_N(name))

        self.patch_size = patch_size
        self.in_chans = in_channels
        self.embed_dim = embed_filters
        self.proj = keras.layers.Conv2D(
            embed_filters, kernel_size=patch_size, strides=patch_size, name=_N(f"{name}/proj")
        )
        self.norm = norm_layer(epsilon=1e-5, name=_N(f"{name}/norm")) if norm_layer is not None else None

    def call(self, x):

        height, width = x.shape[1:3]
        pad_h = (self.patch_size[0] - height % self.patch_size[0]) % self.patch_size[0]
        pad_w = (self.patch_size[1] - width % self.patch_size[1]) % self.patch_size[1]
        x = keras.ops.pad(x, [[0, 0], [0, pad_h], [0, pad_w], [0, 0]])
        x = self.proj(x)

        if self.norm is not None:
            x = self.norm(x)

        return x


class SwinTransformerModel(keras.Model):
    def __init__(
        self,
        patch_size=(4, 4),
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        dropout_rate=0.0,
        attention_dropout_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=keras.layers.LayerNormalization,
        use_absolute_pos_embed=False,
        patch_norm=True,
        return_endpoints=False,
        name="swin_tiny_patch4_window7_224",
        **kwargs,
    ):
        super().__init__(name=_N(name))

        self.patch_size = patch_size
        self.depths = depths
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.use_absolute_pos_embed = use_absolute_pos_embed
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.qk_scale = qk_scale
        self.dropout_rate = dropout_rate
        self.attention_dropout_rate = attention_dropout_rate
        self.drop_path_rate = drop_path_rate
        self.norm_layer = norm_layer
        self.return_endpoints = return_endpoints

    def build(self, input_shape):

        channels = input_shape[-1]
        self.patch_embed = PatchEmbed(
            patch_size=self.patch_size,
            in_channels=channels,
            embed_filters=self.embed_dim,
            norm_layer=self.norm_layer if self.patch_norm else None,
            name="patch_embed",
        )

        if self.use_absolute_pos_embed:
            height, width = input_shape[1:3]
            num_patches_h = (height + self.patch_size[0] - 1) // self.patch_size[0]
            num_patches_w = (width + self.patch_size[1] - 1) // self.patch_size[1]
            self.absolute_pos_embed = self.add_weight(
                name="absolute_pos_embed",
                shape=(1, num_patches_h * num_patches_w, self.embed_dim),
                initializer="zeros",
            )

        self.pos_drop = keras.layers.Dropout(self.dropout_rate, name="postional_dropout")
        dpr = np.linspace(0.0, self.drop_path_rate, sum(self.depths))
        self.basic_layers = []

        for i_layer in range(self.num_layers):
            basic_layer = BasicLayer(
                filters=int(self.embed_dim * 2 ** i_layer),
                depth=self.depths[i_layer],
                num_heads=self.num_heads[i_layer],
                window_size=self.window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=self.qkv_bias,
                qk_scale=self.qk_scale,
                drop=self.dropout_rate,
                attn_drop=self.attention_dropout_rate,
                drop_path_prob=dpr[sum(self.depths[:i_layer]) : sum(self.depths[: i_layer + 1])],
                norm_layer=self.norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                name=_N(f"layers/{i_layer}"),
            )
            self.basic_layers.append(basic_layer)

        super().build(input_shape)

    def call(self, inputs, training=None):
        x = self.patch_embed(inputs)

        if self.use_absolute_pos_embed:
            position_embedding = keras.ops.reshape(
                self.absolute_pos_embed, [1, x.shape[1], x.shape[2], self.embed_dim]
            )
            x = x + keras.ops.cast(position_embedding, x.dtype)

        endpoints = [x]
        x = self.pos_drop(x, training=training)

        for layer in self.basic_layers:
            x, before_downsample = layer(x, training=training)
            endpoints += [before_downsample]

        assert len(endpoints) == len(self.basic_layers) + 1

        if self.return_endpoints:
            return endpoints
        return x


def swin_tiny_224(return_endpoints=False):

    return SwinTransformerModel(
        name="swin_tiny_224",
        window_size=7,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        drop_path_rate=0.1,
        return_endpoints=return_endpoints,
    )


def swin_base_384(return_endpoints=False):

    return SwinTransformerModel(
        name="swin_base_384",
        window_size=12,
        embed_dim=128,
        depths=[2, 2, 18, 2],
        num_heads=[4, 8, 16, 32],
        drop_path_rate=0.2,
        return_endpoints=return_endpoints,
    )


def swin_large_384(return_endpoints=False):

    return SwinTransformerModel(
        name="swin_large_384",
        window_size=12,
        embed_dim=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        drop_path_rate=0.3,
        return_endpoints=return_endpoints,
    )
