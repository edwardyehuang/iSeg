import keras

from iseg.backbones.vit7.block import SelfAttentionBlock
from iseg.backbones.vit7.patch_embed import PatchEmbed
from iseg.backbones.vit7.rope import RopePositionEmbedding
from iseg.utils.slash_utils import replace_slash as _N


def _shape(x):
    static = list(x.shape)
    dynamic = keras.ops.shape(x)
    return [dynamic[i] if size is None else size for i, size in enumerate(static)]


class DinoVisionTransformer(keras.Model):
    def __init__(
        self,
        patch_size=16,
        in_chans=3,
        embed_dim=4096,
        depth=40,
        num_heads=32,
        ffn_ratio=3.0,
        qkv_bias=False,
        proj_bias=True,
        ffn_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1e-5,
        ffn_layer="swiglu",
        n_storage_tokens=4,
        rope_base=100.0,
        rope_min_period=None,
        rope_max_period=None,
        rope_normalize_coords="separate",
        untie_cls_and_patch_norms=False,
        untie_global_and_local_cls_norm=True,
        return_endpoints=False,
        trainable=True,
        name=None,
    ):
        super().__init__(trainable=trainable, name=_N(name))
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.ffn_ratio = ffn_ratio
        self.qkv_bias = qkv_bias
        self.proj_bias = proj_bias
        self.ffn_bias = ffn_bias
        self.drop_path_rate = drop_path_rate
        self.layerscale_init = layerscale_init
        self.ffn_layer = ffn_layer
        self.n_storage_tokens = n_storage_tokens
        self.rope_base = rope_base
        self.rope_min_period = rope_min_period
        self.rope_max_period = rope_max_period
        self.rope_normalize_coords = rope_normalize_coords
        self.untie_cls_and_patch_norms = untie_cls_and_patch_norms
        self.untie_global_and_local_cls_norm = untie_global_and_local_cls_norm
        self.return_endpoints = return_endpoints

    def build(self, input_shape):
        self.patch_embed = PatchEmbed(
            self.patch_size,
            self.embed_dim,
            in_chans=self.in_chans,
            name="patch_embed",
        )
        self.cls_token = self.add_weight(
            name="cls_token",
            shape=(1, 1, self.embed_dim),
            initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True,
        )
        if self.n_storage_tokens > 0:
            self.storage_tokens = self.add_weight(
                name="storage_tokens",
                shape=(1, self.n_storage_tokens, self.embed_dim),
                initializer=keras.initializers.TruncatedNormal(stddev=0.02),
                trainable=True,
            )
        else:
            self.storage_tokens = None
        self.mask_token = self.add_weight(
            name="mask_token",
            shape=(1, self.embed_dim),
            initializer=keras.initializers.Zeros(),
            trainable=True,
        )
        self.rope_embed = RopePositionEmbedding(
            self.embed_dim,
            self.num_heads,
            base=self.rope_base,
            min_period=self.rope_min_period,
            max_period=self.rope_max_period,
            normalize_coords=self.rope_normalize_coords,
            rescale_coords=2.0,
            name="rope_embed",
        )
        self.blocks = [
            SelfAttentionBlock(
                self.embed_dim,
                self.num_heads,
                ffn_ratio=self.ffn_ratio,
                qkv_bias=self.qkv_bias,
                proj_bias=self.proj_bias,
                ffn_bias=self.ffn_bias,
                drop_path=self.drop_path_rate,
                init_values=self.layerscale_init,
                ffn_layer=self.ffn_layer,
                name=_N(f"blocks/{index}"),
            )
            for index in range(self.depth)
        ]
        self.norm = keras.layers.LayerNormalization(epsilon=1e-5, name="norm")
        self.cls_norm = (
            keras.layers.LayerNormalization(epsilon=1e-5, name="cls_norm")
            if self.untie_cls_and_patch_norms
            else None
        )
        self.local_cls_norm = (
            keras.layers.LayerNormalization(epsilon=1e-5, name="local_cls_norm")
            if self.untie_global_and_local_cls_norm
            else None
        )
        if self.local_cls_norm is not None:
            self.local_cls_norm.build((None, self.embed_dim))
        self.head = keras.layers.Identity()
        super().build(input_shape)

    def prepare_tokens_with_masks(self, inputs, masks=None):
        x = self.patch_embed(inputs)
        batch_size, height, width, channels = _shape(x)
        x = keras.ops.reshape(x, (batch_size, height * width, channels))
        if masks is not None:
            x = keras.ops.where(
                keras.ops.expand_dims(masks, axis=-1),
                keras.ops.cast(self.mask_token, x.dtype),
                x,
            )
            cls_token = self.cls_token
        else:
            cls_token = self.cls_token + 0 * self.mask_token
        cls_token = keras.ops.cast(cls_token, x.dtype)
        cls_token = keras.ops.broadcast_to(cls_token, (batch_size, 1, channels))
        if self.storage_tokens is not None:
            storage_tokens = keras.ops.cast(self.storage_tokens, x.dtype)
            storage_tokens = keras.ops.broadcast_to(
                storage_tokens,
                (batch_size, self.n_storage_tokens, channels),
            )
            x = keras.ops.concatenate([cls_token, storage_tokens, x], axis=1)
        else:
            x = keras.ops.concatenate([cls_token, x], axis=1)
        return x, height, width

    def forward_features(self, inputs, masks=None, training=None):
        x, height, width = self.prepare_tokens_with_masks(inputs, masks)
        patch_embedding = x[:, self.n_storage_tokens + 1 :, :]
        rope = self.rope_embed(height=height, width=width, training=training)
        endpoints = []
        for block in self.blocks:
            x = block(x, rope=rope, training=training)
            endpoints.append(x)
        pre_norm = x
        prefix = self.n_storage_tokens + 1
        cls_norm = self.cls_norm if self.untie_cls_and_patch_norms else self.norm
        cls_reg = cls_norm(x[:, :prefix, :])
        x_norm_patch = self.norm(x[:, prefix:, :])
        return {
            "x_norm_clstoken": cls_reg[:, 0],
            "x_storage_tokens": cls_reg[:, 1:],
            "x_norm_patchtokens": x_norm_patch,
            "x_prenorm": pre_norm,
            "patch_embedding": patch_embedding,
            "endpoints": endpoints,
            "height": height,
            "width": width,
        }

    def call(self, inputs, masks=None, training=None):
        features = self.forward_features(inputs, masks=masks, training=training)
        if not self.return_endpoints:
            return self.head(features["x_norm_clstoken"])
        batch_size = keras.ops.shape(inputs)[0]
        height, width = features["height"], features["width"]
        endpoints = [features["x_norm_clstoken"]]
        endpoints.append(
            keras.ops.reshape(
                features["patch_embedding"],
                (batch_size, height, width, self.embed_dim),
            )
        )
        for block_output in features["endpoints"]:
            normalized = self.norm(block_output)
            patch_tokens = normalized[:, self.n_storage_tokens + 1 :, :]
            endpoints.append(
                keras.ops.reshape(
                    patch_tokens, (batch_size, height, width, self.embed_dim)
                )
            )
        return endpoints

    def decay_lr(self, rate=0.99):
        from iseg.backbones.utils.layerwise_decay import decay_layers_lr

        matched_weights = [self.cls_token] if self.cls_token is not None else []
        decay_layers_lr(list(self.blocks), weights=matched_weights, rate=rate)


def vit7(return_endpoints=False, **kwargs):
    return DinoVisionTransformer(
        return_endpoints=return_endpoints,
        name="vit7",
        **kwargs,
    )
