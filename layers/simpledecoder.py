import keras

from iseg.utils import resize_image
from iseg.layers.model_builder import ConvNormAct
from iseg.utils.keras3_utils import _N


class SimpleDecoder(keras.Model):
    def __init__(self, low_level_filters=48, mlp_filters=256, name=None):
        super().__init__(name=_N(name))
        self.low_level_filters = low_level_filters
        self.low_level_entry_conv = ConvNormAct(
            self.low_level_filters, (1, 1), name="low_level_entry_conv"
        )
        self.finetune_conv0 = ConvNormAct(
            mlp_filters, (3, 3), name="finetune_conv0"
        )
        self.finetune_conv1 = ConvNormAct(
            mlp_filters, (3, 3), name="finetune_conv1"
        )

    def call(self, inputs, training=None, **kwargs):
        low_level_features, result_features = tuple(inputs)
        low_level_features = self.low_level_entry_conv(
            low_level_features, training=training
        )
        x = resize_image(result_features, size=low_level_features.shape[1:3])
        x = keras.ops.cast(x, low_level_features.dtype)
        x = keras.ops.concatenate([low_level_features, x], axis=-1)
        x = self.finetune_conv0(x, training=training)
        return self.finetune_conv1(x, training=training)
