import keras

from iseg.backbones.vit7.attention import SelfAttention
from iseg.backbones.vit7.ffn import Mlp, SwiGLUFFN
from iseg.backbones.vit7.layer_scale import LayerScale
from iseg.utils.slash_utils import replace_slash as _N


class SelfAttentionBlock(keras.Model):
    def __init__(
        self,
        dim,
        num_heads,
        ffn_ratio=3.0,
        qkv_bias=False,
        proj_bias=True,
        ffn_bias=True,
        drop_path=0.0,
        init_values=1e-5,
        ffn_layer="swiglu",
        name=None,
    ):
        super().__init__(name=_N(name))
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_ratio = ffn_ratio
        self.qkv_bias = qkv_bias
        self.proj_bias = proj_bias
        self.ffn_bias = ffn_bias
        self.drop_path = drop_path
        self.init_values = init_values
        self.ffn_layer = ffn_layer

    def build(self, input_shape):
        self.norm1 = keras.layers.LayerNormalization(epsilon=1e-5, name="norm1")
        self.attn = SelfAttention(
            self.dim,
            self.num_heads,
            qkv_bias=self.qkv_bias,
            proj_bias=self.proj_bias,
            name="attn",
        )
        self.ls1 = (
            LayerScale(self.init_values, name="ls1")
            if self.init_values is not None
            else None
        )
        self.norm2 = keras.layers.LayerNormalization(epsilon=1e-5, name="norm2")
        hidden_features = int(self.dim * self.ffn_ratio)
        if self.ffn_layer == "swiglu":
            self.mlp = SwiGLUFFN(self.dim, hidden_features, name="mlp")
        elif self.ffn_layer == "mlp":
            self.mlp = Mlp(self.dim, hidden_features, name="mlp")
        else:
            raise ValueError(f"Unknown FFN layer: {self.ffn_layer}")
        self.ls2 = (
            LayerScale(self.init_values, name="ls2")
            if self.init_values is not None
            else None
        )
        super().build(input_shape)

    def call(self, inputs, rope=None, training=None):
        x = self.attn(self.norm1(inputs), rope=rope, training=training)
        if self.ls1 is not None:
            x = self.ls1(x)
        x = inputs + x
        residual = self.mlp(self.norm2(x))
        if self.ls2 is not None:
            residual = self.ls2(residual)
        return x + residual
