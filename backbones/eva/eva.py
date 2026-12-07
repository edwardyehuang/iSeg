# ====================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ====================================================================

import math

import keras
import numpy as np

from iseg.backbones.eva.rotar_embedding_cat import RotaryEmbeddingCat
from iseg.backbones.eva.block import EvaBlock
from iseg.utils.slash_utils import replace_slash as _N


def _to_2d_tuple(value):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"Expected a scalar or a pair, received {value}")
        return tuple(value)
    return (value, value)


def _tensor_shape(x):
    shape = list(x.shape)
    dynamic_shape = keras.ops.shape(x)
    for index, size in enumerate(shape):
        if size is None:
            shape[index] = dynamic_shape[index]
    return shape


def resample_absolute_position_embedding(
    position_embedding,
    target_size,
    source_size=None,
    num_prefix_tokens=1,
    method="bicubic",
    antialias=False,
):
    position_embedding = keras.ops.convert_to_tensor(position_embedding)
    batch_size, num_pos_tokens, channels = _tensor_shape(position_embedding)
    target_size = tuple(target_size)

    if num_prefix_tokens:
        spatial_pos_embedding = position_embedding[:, num_prefix_tokens:]
        prefix_pos_embedding = position_embedding[:, :num_prefix_tokens]
        num_spatial_pos_tokens = num_pos_tokens - num_prefix_tokens
    else:
        spatial_pos_embedding = position_embedding
        prefix_pos_embedding = None
        num_spatial_pos_tokens = num_pos_tokens

    if source_size is None:
        source_side = math.isqrt(num_spatial_pos_tokens)
        if source_side * source_side != num_spatial_pos_tokens:
            raise ValueError("source_size is required for a non-square position embedding")
        source_size = (source_side, source_side)
    source_size = tuple(source_size)

    if source_size == target_size:
        return position_embedding

    original_dtype = position_embedding.dtype
    spatial_pos_embedding = keras.ops.reshape(
        spatial_pos_embedding,
        [batch_size, source_size[0], source_size[1], channels],
    )
    spatial_pos_embedding = keras.ops.image.resize(
        spatial_pos_embedding,
        target_size,
        interpolation=method,
        antialias=antialias,
    )
    output_embedding = keras.ops.reshape(
        spatial_pos_embedding,
        [batch_size, target_size[0] * target_size[1], channels],
    )
    output_embedding = keras.ops.cast(output_embedding, original_dtype)
    if prefix_pos_embedding is not None:
        output_embedding = keras.ops.concatenate(
            [prefix_pos_embedding, output_embedding],
            axis=1,
        )
    return output_embedding


class PatchEmbed(keras.Model):
    def __init__(
        self,
        patch_size=(4, 4),
        weights_patch_size=None,
        embed_filters=96,
        norm_layer=None,
        strides=None,
        padding="same",
        name=None,
    ):
        super().__init__(name=_N(name))
        self.patch_size = _to_2d_tuple(patch_size)
        self.weights_patch_size = (
            None if weights_patch_size is None else _to_2d_tuple(weights_patch_size)
        )
        self.embed_filters = embed_filters
        self.norm_layer = norm_layer
        self.strides = None if strides is None else _to_2d_tuple(strides)
        self.padding = padding

    def build(self, input_shape):
        weights_patch_size = self.weights_patch_size or self.patch_size
        if self.strides is None:
            self.strides = weights_patch_size
        self.proj = keras.layers.Conv2D(
            self.embed_filters,
            kernel_size=weights_patch_size,
            strides=self.strides,
            name=_N(f"{self.name}/projection"),
            padding=self.padding,
        )
        self.norm = (
            self.norm_layer(epsilon=1e-5, name=_N(f"{self.name}/norm"))
            if self.norm_layer is not None
            else None
        )
        super().build(input_shape)

    def call(self, inputs):
        x = self.proj(inputs)
        if self.norm is not None:
            x = self.norm(x)
        return x


class Eva(keras.Model):
    def __init__(
        self,
        pretrain_img_size=224,
        pretrain_patch_size=14,
        patch_size=16,
        embed_filters=768,
        depth=12,
        num_heads=12,
        qkv_bias=True,
        qkv_fused=True,
        mlp_ratio=4.0,
        swiglu_mlp=False,
        scale_mlp=False,
        scale_attention_inner=False,
        droppout_rate=0.0,
        pos_droppout_rate=0.0,
        attention_dropout_rate=0.0,
        projection_dropout_rate=0.0,
        drop_path_rate=0.0,
        init_values=None,
        use_class_token=True,
        use_abs_pos_emb=True,
        use_rot_pos_emb=True,
        use_post_norm=False,
        dynamic_img_size=True,
        ref_feat_shape=None,
        patch_padding="valid",
        return_endpoints=False,
        trainable=True,
        name=None,
    ):
        super().__init__(trainable=trainable, name=_N(name))

        self.pretrain_img_size = pretrain_img_size
        self.pretrain_patch_size = pretrain_patch_size
        self.patch_size = patch_size
        self.embed_filters = embed_filters
        self.depth = depth
        self.num_heads = num_heads
        self.qkv_bias = qkv_bias
        self.qkv_fused = qkv_fused
        self.mlp_ratio = mlp_ratio
        self.swiglu_mlp = swiglu_mlp
        self.scale_mlp = scale_mlp
        self.scale_attention_inner = scale_attention_inner
        self.droppout_rate = droppout_rate
        self.pos_droppout_rate = pos_droppout_rate
        self.attention_dropout_rate = attention_dropout_rate
        self.projection_dropout_rate = projection_dropout_rate
        self.drop_path_rate = drop_path_rate
        self.init_values = init_values
        self.use_class_token = use_class_token
        self.use_abs_pos_emb = use_abs_pos_emb
        self.use_rot_pos_emb = use_rot_pos_emb
        self.use_post_norm = use_post_norm
        self.dynamic_img_size = dynamic_img_size
        self.ref_feat_shape = ref_feat_shape
        self.patch_padding = patch_padding
        self.return_endpoints = return_endpoints

    def build(self, input_shape):
        input_height, input_width = input_shape[1:3]
        if input_height is None or input_width is None:
            raise ValueError("Eva requires a fixed spatial shape when it is built")

        self.patch_embed = PatchEmbed(
            patch_size=self.patch_size,
            weights_patch_size=self.pretrain_patch_size,
            embed_filters=self.embed_filters,
            padding=self.patch_padding,
            name="patch_embed",
        )

        grid_size_h = input_height // self.pretrain_patch_size
        grid_size_w = input_width // self.pretrain_patch_size
        self.grid_size = [grid_size_h, grid_size_w]
        num_patches = grid_size_h * grid_size_w

        pretrain_img_size_h, pretrain_img_size_w = _to_2d_tuple(self.pretrain_img_size)
        self.pretrain_grid_size = [
            pretrain_img_size_h // self.pretrain_patch_size,
            pretrain_img_size_w // self.pretrain_patch_size,
        ]
        self.num_prefix_tokens = 1 if self.use_class_token else 0

        self.class_token = (
            self.add_weight(
                name="class_token",
                shape=[1, 1, self.embed_filters],
                initializer=keras.initializers.Zeros(),
                trainable=True,
            )
            if self.use_class_token
            else None
        )
        self.position_embedding = (
            self.add_weight(
                name="pos_embed",
                shape=[1, num_patches + self.num_prefix_tokens, self.embed_filters],
                initializer=keras.initializers.Zeros(),
                trainable=True,
            )
            if self.use_abs_pos_emb
            else None
        )
        self.pos_droppout = keras.layers.Dropout(
            rate=self.pos_droppout_rate,
            name="pos_droppout",
        )

        if self.use_rot_pos_emb:
            ref_feat_shape = (
                _to_2d_tuple(self.ref_feat_shape)
                if self.ref_feat_shape is not None
                else None
            )
            self.rope = RotaryEmbeddingCat(
                filters=self.embed_filters // self.num_heads,
                in_pixels=False,
                feat_shape=(
                    None
                    if self.dynamic_img_size
                    else list(_to_2d_tuple(self.grid_size))
                ),
                ref_feat_shape=ref_feat_shape,
                name="rotary_embedding_cat",
            )
        else:
            self.rope = None

        drop_path_rates = np.linspace(0.0, self.drop_path_rate, self.depth)
        self.blocks = []
        for i in range(self.depth):
            self.blocks.append(
                EvaBlock(
                    num_heads=self.num_heads,
                    qkv_bias=self.qkv_bias,
                    qkv_fused=self.qkv_fused,
                    mlp_ratio=self.mlp_ratio,
                    swiglu_mlp=self.swiglu_mlp,
                    scale_mlp=self.scale_mlp,
                    scale_attention_inner=self.scale_attention_inner,
                    attention_dropout_rate=self.attention_dropout_rate,
                    projection_dropout_rate=self.projection_dropout_rate,
                    drop_path_rate=drop_path_rates[i],
                    init_values=self.init_values,
                    use_post_norm=self.use_post_norm,
                    class_token_size=self.num_prefix_tokens,
                    name=_N(f"blocks/{i}"),
                )
            )
        super().build(input_shape)

    def validate_position_embedding_shape(self, shape):
        if self.position_embedding is None:
            raise ValueError("This Eva model does not use absolute position embeddings")
        shape = tuple(shape)
        expected_tokens = (
            self.pretrain_grid_size[0] * self.pretrain_grid_size[1]
            + self.num_prefix_tokens
        )
        expected_shape = (1, expected_tokens, self.embed_filters)
        if shape != expected_shape:
            raise ValueError(
                f"Position embedding shape mismatch: expected {expected_shape}, received {shape}"
            )

    def assign_position_embedding(self, value):
        self.validate_position_embedding_shape(value.shape)
        value = resample_absolute_position_embedding(
            position_embedding=value,
            target_size=self.grid_size,
            source_size=self.pretrain_grid_size,
            num_prefix_tokens=self.num_prefix_tokens,
            method="bicubic",
        )
        self.position_embedding.assign(
            keras.ops.cast(value, self.position_embedding.dtype)
        )

    def _pos_embed(self, x, training=None):
        batch_size, height, width, channels = _tensor_shape(x)
        x = keras.ops.reshape(x, [batch_size, height * width, channels])

        if self.use_class_token:
            class_token = keras.ops.cast(self.class_token, x.dtype)
            class_token = keras.ops.broadcast_to(
                class_token,
                [batch_size, 1, channels],
            )
            x = keras.ops.concatenate([class_token, x], axis=1)

        if self.position_embedding is not None:
            pos_embed = keras.ops.cast(self.position_embedding, x.dtype)
            if self.dynamic_img_size:
                pos_embed = resample_absolute_position_embedding(
                    position_embedding=pos_embed,
                    target_size=(height, width),
                    source_size=self.grid_size,
                    num_prefix_tokens=self.num_prefix_tokens,
                    method="bilinear",
                )
            x = x + pos_embed

        return self.pos_droppout(x, training=training)

    def decay_lr(self, rate=0.99):
        from iseg.backbones.utils.layerwise_decay import decay_layers_lr

        layers = list(self.blocks)
        decay_weight_names = []
        if self.class_token is not None:
            decay_weight_names.append(self.class_token.name)

        matched_weights = []
        for weight in self.trainable_weights:
            if any(name in weight.name for name in decay_weight_names):
                matched_weights.append(weight)
        decay_layers_lr(layers, weights=matched_weights, rate=rate)

    def call(self, inputs, training=None):
        x = self.patch_embed(inputs)
        patch_embedding = x
        batch_size, height, width, channels = _tensor_shape(x)
        rope = self.rope([height, width]) if self.rope is not None else None
        x = self._pos_embed(x, training=training)

        endpoints = []
        for block in self.blocks:
            x = block(x, rope=rope, training=training)
            patch_tokens = x[:, self.num_prefix_tokens :, :]
            patch_tokens = keras.ops.reshape(
                patch_tokens,
                [batch_size, height, width, channels],
            )
            endpoints.append(patch_tokens)

        class_token = x[:, : self.num_prefix_tokens, :]
        if self.return_endpoints:
            return [class_token, patch_embedding] + endpoints
        return x


def EVA02_large_patch14_448(return_endpoints=False):
    return Eva(
        pretrain_img_size=448,
        pretrain_patch_size=14,
        patch_size=14,
        embed_filters=1024,
        depth=24,
        num_heads=16,
        qkv_fused=False,
        mlp_ratio=4 * 2 / 3,
        swiglu_mlp=True,
        scale_mlp=True,
        scale_attention_inner=False,
        drop_path_rate=0.3,
        init_values=None,
        use_class_token=True,
        use_abs_pos_emb=True,
        use_rot_pos_emb=True,
        use_post_norm=False,
        return_endpoints=return_endpoints,
        name="eva02_large_patch14_448",
    )


def EVA02_large_patch14_224(return_endpoints=False):
    return Eva(
        pretrain_img_size=224,
        pretrain_patch_size=14,
        patch_size=14,
        embed_filters=1024,
        depth=24,
        num_heads=16,
        qkv_fused=False,
        mlp_ratio=4 * 2 / 3,
        swiglu_mlp=True,
        scale_mlp=True,
        scale_attention_inner=False,
        drop_path_rate=0.3,
        init_values=None,
        use_class_token=True,
        use_abs_pos_emb=True,
        use_rot_pos_emb=True,
        use_post_norm=False,
        return_endpoints=return_endpoints,
        name="eva02_large_patch14_224",
    )


def EVA02_large_patch16_224(return_endpoints=False):
    return Eva(
        pretrain_img_size=224,
        pretrain_patch_size=16,
        patch_size=16,
        embed_filters=1024,
        depth=24,
        num_heads=16,
        qkv_fused=False,
        mlp_ratio=4 * 2 / 3,
        swiglu_mlp=True,
        scale_mlp=True,
        scale_attention_inner=False,
        drop_path_rate=0.3,
        init_values=None,
        use_class_token=True,
        use_abs_pos_emb=True,
        use_rot_pos_emb=True,
        use_post_norm=False,
        return_endpoints=return_endpoints,
        name="eva02_large_patch16_224",
    )


def EVA02_large_patch16_512_COCO(return_endpoints=False):
    return Eva(
        pretrain_img_size=512,
        pretrain_patch_size=16,
        patch_size=16,
        embed_filters=1024,
        depth=24,
        num_heads=16,
        qkv_fused=False,
        mlp_ratio=4 * 2 / 3,
        swiglu_mlp=True,
        scale_mlp=True,
        scale_attention_inner=False,
        drop_path_rate=0.3,
        init_values=None,
        use_class_token=True,
        use_abs_pos_emb=True,
        use_rot_pos_emb=True,
        use_post_norm=False,
        return_endpoints=return_endpoints,
        name="eva02_large_patch16_512_coco",
    )


def EVA02_large_patch16_512_MV(return_endpoints=False):
    return Eva(
        pretrain_img_size=(512, 1024),
        pretrain_patch_size=16,
        patch_size=16,
        embed_filters=1024,
        depth=24,
        num_heads=16,
        qkv_fused=False,
        mlp_ratio=4 * 2 / 3,
        swiglu_mlp=True,
        scale_mlp=True,
        scale_attention_inner=False,
        drop_path_rate=0.3,
        init_values=None,
        use_class_token=True,
        use_abs_pos_emb=True,
        use_rot_pos_emb=True,
        use_post_norm=False,
        return_endpoints=return_endpoints,
        name="eva02_large_patch16_512_coco",
    )


def EVA02_tiny_patch_14_336(return_endpoints=False):
    return Eva(
        pretrain_img_size=336,
        pretrain_patch_size=14,
        patch_size=14,
        embed_filters=192,
        depth=12,
        num_heads=3,
        qkv_fused=True,
        mlp_ratio=4 * 2 / 3,
        swiglu_mlp=True,
        scale_mlp=False,
        scale_attention_inner=False,
        drop_path_rate=0.0,
        init_values=None,
        use_class_token=True,
        use_abs_pos_emb=True,
        use_rot_pos_emb=True,
        use_post_norm=False,
        return_endpoints=return_endpoints,
        name="eva02_tiny_patch_14_336",
    )
