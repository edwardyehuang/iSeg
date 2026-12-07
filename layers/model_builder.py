# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import jax
import keras
import iseg.static_strings as ss

from iseg.layers.normalizations import normalization, SYNC_BATCH_NORM
from iseg.layers.groupnorm import GroupNormalization
from iseg.layers.rmsnorm import RMSNormalization
from iseg.utils.common import resize_image
from iseg.utils.keras3_utils import _N


def get_training_value(training=None):
    if isinstance(training, int):
        return bool(training)
    return training


class ConvNormAct(keras.Model):
    def __init__(
        self,
        filters=256,
        kernel_size=1,
        dilation_rate=1,
        use_bn=True,
        activation="relu",
        kernel_initializer="glorot_uniform",
        dropout_rate=0,
        dropout_before_bn=False,
        trainable=True,
        use_bias=False,
        groups=1,
        conv_func=keras.layers.Conv2D,
        norm_func=normalization,
        name=None,
    ):
        super().__init__(
            trainable=trainable,
            name=_N(name) if name is not None else "ConvBnRelu",
        )
        self.conv = conv_func(
            filters,
            kernel_size,
            padding="same",
            use_bias=use_bias,
            kernel_initializer=kernel_initializer,
            dilation_rate=dilation_rate,
            groups=groups,
            trainable=trainable,
            name=f"{name}_conv",
        )
        self.bn = (
            None
            if not use_bn
            else norm_func(trainable=trainable, name=f"{name}_bn")
        )
        self.activation = keras.activations.get(activation)
        if self.activation is False:
            self.activation = None
        self.dropout = None
        self.dropout_before_bn = dropout_before_bn
        if dropout_rate > 0:
            self.dropout = keras.layers.Dropout(
                dropout_rate, name=f"{name}_dropout"
            )

    def call(self, inputs, training=None):
        x = self.conv(inputs)
        should_dropout = self.dropout is not None and self.trainable
        if should_dropout and self.dropout_before_bn:
            x = self.dropout(x, training=training)
        if self.bn is not None:
            x = self.bn(x, training=training)
        if self.activation is not None:
            x = self.activation(x)
        if should_dropout and not self.dropout_before_bn:
            x = self.dropout(x, training=training)
        return x

    def reset_weights(self):
        self._reset_weight(self.conv.kernel, self.conv.kernel_initializer)
        if self.conv.use_bias:
            self._reset_weight(self.conv.bias, self.conv.bias_initializer)
        if self.bn is not None:
            self._reset_weight(self.bn.beta, self.bn.beta_initializer)
            self._reset_weight(self.bn.gamma, self.bn.gamma_initializer)
            self._reset_weight(
                self.bn.moving_mean, self.bn.moving_mean_initializer
            )
            self._reset_weight(
                self.bn.moving_variance, self.bn.moving_variance_initializer
            )

    @staticmethod
    def _reset_weight(weight, initializer):
        weight.assign(initializer(weight.shape, weight.dtype))


class SepConvBnReLU(keras.Model):
    def __init__(
        self,
        filters,
        kernel_size,
        apply_bn=True,
        dilation_rate=1,
        activation=keras.activations.relu,
        apply_pointwise=True,
        apply_pointwise_bn=True,
        name=None,
    ):
        super().__init__(name=_N(name))
        self.use_bn = apply_bn
        self.activation = activation
        self.apply_pointwise = apply_pointwise
        self.depthwise_conv = keras.layers.DepthwiseConv2D(
            kernel_size,
            padding="same",
            dilation_rate=dilation_rate,
            use_bias=False,
            name="depthwise_conv",
        )
        if self.use_bn:
            self.depthwise_bn = normalization(name="depthwise_bn")
        if self.apply_pointwise:
            self.pointwise_conv = ConvNormAct(
                filters,
                use_bn=apply_pointwise_bn,
                activation=activation,
                name="pointwise_conv",
            )

    def call(self, inputs, training=None):
        x = self.depthwise_conv(inputs)
        if self.use_bn:
            x = self.depthwise_bn(x, training=training)
        if self.activation is not None:
            x = self.activation(x)
        if self.apply_pointwise:
            x = self.pointwise_conv(x, training=training)
        return x


class NormConvAct(keras.Model):
    def __init__(
        self,
        filters=256,
        kernel_size=1,
        dilation_rate=(1, 1),
        use_norm=True,
        norm_type=ss.LN,
        ln_epsilon=1e-6,
        activation="gelu",
        conv_kernel_initializer="glorot_uniform",
        dropout_rate=0,
        trainable=True,
        use_bias=True,
        groups=1,
        name=None,
    ):
        super().__init__(trainable=trainable, name=_N(name))
        del dropout_rate
        self.ln = None
        if use_norm:
            if norm_type == ss.BN:
                self.ln = normalization(
                    trainable=trainable,
                    epsilon=ln_epsilon,
                    method=SYNC_BATCH_NORM,
                    name=f"{self.name}_bn",
                )
            elif norm_type == ss.LN or norm_type == ss.GN:
                if groups == 1:
                    self.ln = keras.layers.LayerNormalization(
                        trainable=trainable,
                        epsilon=ln_epsilon,
                        name=f"{self.name}_ln",
                    )
                elif groups > 1:
                    self.ln = GroupNormalization(
                        groups=groups,
                        axis=-1,
                        epsilon=ln_epsilon,
                        trainable=trainable,
                        name=f"{self.name}_ln",
                    )
                else:
                    raise ValueError(f"Invalid groups value: {groups}")
            elif norm_type == ss.RMSN:
                self.ln = RMSNormalization(
                    epsilon=ln_epsilon,
                    trainable=trainable,
                    name=f"{self.name}_rmsn",
                )
            else:
                raise ValueError(f"Invalid norm_type: {norm_type}")

        self.conv = keras.layers.Conv2D(
            filters,
            kernel_size,
            padding="same",
            use_bias=use_bias,
            kernel_initializer=conv_kernel_initializer,
            dilation_rate=dilation_rate,
            trainable=trainable,
            activation=activation,
            name=f"{self.name}_conv",
        )

    def call(self, inputs, training=None):
        if self.ln is not None:
            inputs = self.ln(inputs, training=training)
        return self.conv(inputs)

    def reset_weights(self):
        self._reset_weight(self.conv.kernel, self.conv.kernel_initializer)
        if self.conv.use_bias:
            self._reset_weight(self.conv.bias, self.conv.bias_initializer)
        if self.ln is not None:
            self._reset_weight(self.ln.beta, self.ln.beta_initializer)
            self._reset_weight(self.ln.gamma, self.ln.gamma_initializer)

    @staticmethod
    def _reset_weight(weight, initializer):
        weight.assign(initializer(weight.shape, weight.dtype))


class ImageLevelBlock(keras.Model):
    def __init__(self, filters=256, pooling_axis=(1, 2), name=None):
        super().__init__(name=_N(name) if name is not None else "ImageLevelBlock")
        self.convbnrelu = ConvNormAct(filters, (1, 1), name="conv")
        self.pooling_axis = pooling_axis

    def call(self, inputs, training=None):
        inputs_dtype = inputs.dtype
        inputs_size = inputs.shape[1:3]
        x = keras.ops.mean(inputs, axis=self.pooling_axis, keepdims=True)
        x = self.convbnrelu(x, training=training)
        x = keras.ops.ones((1, *inputs_size, 1), dtype=x.dtype) * x
        return keras.ops.cast(x, inputs_dtype)


class CommonEndBlock(keras.Model):
    def __init__(self, filters=256, num_class=21, dropout_rate=0.1, name=None):
        super().__init__(name=_N(name))
        self.filters = filters
        self.num_class = num_class
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        self.end_conv = ConvNormAct(
            self.filters, dropout_rate=self.dropout_rate, name="end_conv"
        )
        self.logits_conv = keras.layers.Conv2D(
            self.num_class, (1, 1), name="logits_conv"
        )
        super().build(input_shape)

    def call(self, inputs, training=False):
        x, original_inputs = inputs
        x = self.end_conv(x, training=training)
        x = self.logits_conv(x)
        x = resize_image(x, original_inputs.shape[1:3])
        return keras.ops.cast(x, "float32")


def parallel_map(fn, elements, dtype=None, use_map_fn=False, parallel_iterations=8):
    del dtype, parallel_iterations
    if use_map_fn:
        return keras.ops.stack([fn(element) for element in elements])
    return jax.vmap(fn)(elements)


def drop_connect(inputs, drop_connect_rate, training=None, seed=None):
    training = get_training_value(training)
    if not training:
        return inputs

    keep_prob = 1.0 - drop_connect_rate
    random_tensor = keras.random.uniform(
        (inputs.shape[0], 1, 1, 1),
        minval=keep_prob,
        maxval=1.0 + keep_prob,
        dtype=inputs.dtype,
        seed=seed,
    )
    binary_tensor = keras.ops.floor(random_tensor)
    return inputs / keep_prob * binary_tensor
