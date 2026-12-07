import keras

from iseg.utils.value_utils import values_to_tuple_2d


class DCNv2_Base(keras.layers.Layer):
    def __init__(
        self,
        filters,
        kernel_size,
        dilation_rate=1,
        use_bias=True,
        kernel_initializer="glorot_uniform",
        bias_initializer="zeros",
        kernel_regularizer=None,
        bias_regularizer=None,
        use_custom_offset=False,
        activation=None,
        use_jit_compile=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = values_to_tuple_2d(kernel_size)
        self.stride = (1, 1, 1, 1)
        self.dilation = values_to_tuple_2d(dilation_rate)
        self.deformable_groups = 1
        self.use_bias = use_bias
        self.kernel_initializer = kernel_initializer
        self.bias_initializer = bias_initializer
        self.kernel_regularizer = kernel_regularizer
        self.bias_regularizer = bias_regularizer
        self.use_custom_offset = use_custom_offset
        self.activation = keras.activations.get(activation)
        self.use_jit_compile = use_jit_compile

    def build(self, input_shape):
        if self.use_custom_offset:
            input_channels = input_shape[0][-1]
        else:
            input_channels = input_shape[-1]

        self.kernel = self.add_weight(
            name="kernel",
            shape=self.kernel_size + (input_channels, self.filters),
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            trainable=True,
            dtype="float32",
        )
        if self.use_bias:
            self.bias = self.add_weight(
                name="bias",
                shape=(self.filters,),
                initializer=self.bias_initializer,
                regularizer=self.bias_regularizer,
                trainable=True,
                dtype="float32",
            )
        self.offset_kernel = self.add_weight(
            name="offset_kernel",
            shape=self.kernel_size
            + (
                input_channels,
                3 * self.deformable_groups * self.kernel_size[0] * self.kernel_size[1],
            ),
            initializer="zeros",
            trainable=True,
            dtype="float32",
        )
        self.offset_bias = self.add_weight(
            name="offset_bias",
            shape=(3 * self.kernel_size[0] * self.kernel_size[1] * self.deformable_groups,),
            initializer="zeros",
            trainable=True,
            dtype="float32",
        )

        self.ks = self.kernel_size[0] * self.kernel_size[1]
        self.ph = (self.kernel_size[0] - 1) // 2
        self.pw = (self.kernel_size[1] - 1) // 2
        self._patch_y = [p // self.kernel_size[1] - self.ph for p in range(self.ks)]
        self._patch_x = [p % self.kernel_size[1] - self.pw for p in range(self.ks)]
        super().build(input_shape)

    def _forward(self, x, offset):
        offset = keras.ops.conv(
            offset,
            keras.ops.cast(self.offset_kernel, offset.dtype),
            strides=1,
            padding="same",
            dilation_rate=self.dilation,
        )
        offset = offset + keras.ops.cast(self.offset_bias, offset.dtype)
        bs, ih, iw, ic = x.shape
        compute_dtype = "float64" if offset.dtype == "float64" else "float32"

        oyox = keras.ops.cast(offset[..., : 2 * self.ks], compute_dtype)
        oyox = keras.ops.reshape(oyox, (bs, ih, iw, self.ks, 2))
        mask = keras.ops.sigmoid(
            keras.ops.cast(offset[..., 2 * self.ks :], compute_dtype)
        )
        grid_y = (
            keras.ops.arange(ih, dtype=compute_dtype)[:, None]
            + keras.ops.convert_to_tensor(self._patch_y, dtype=compute_dtype)[None, :]
            + self.ph
        )
        grid_x = (
            keras.ops.arange(iw, dtype=compute_dtype)[:, None]
            + keras.ops.convert_to_tensor(self._patch_x, dtype=compute_dtype)[None, :]
            + self.pw
        )
        pos_y = grid_y[None, :, None, :] + oyox[..., 0]
        pos_x = grid_x[None, None, :, :] + oyox[..., 1]

        ih_pad = ih + 2 * self.ph
        iw_pad = iw + 2 * self.pw
        y_max = float(ih_pad - 1)
        x_max = float(iw_pad - 1)
        iy0 = keras.ops.floor(pos_y)
        ix0 = keras.ops.floor(pos_x)
        iy1 = keras.ops.clip(iy0 + 1.0, 0.0, y_max)
        ix1 = keras.ops.clip(ix0 + 1.0, 0.0, x_max)
        iy0 = keras.ops.clip(iy0, 0.0, y_max)
        ix0 = keras.ops.clip(ix0, 0.0, x_max)
        pos_y = keras.ops.clip(pos_y, 0.0, y_max)
        pos_x = keras.ops.clip(pos_x, 0.0, x_max)

        dy0 = pos_y - iy0
        dy1 = iy1 - pos_y
        dx0 = pos_x - ix0
        dx1 = ix1 - pos_x
        weights = [
            mask * (dy0 * dx0),
            mask * (dy0 * dx1),
            mask * (dy1 * dx0),
            mask * (dy1 * dx1),
        ]
        corner_iy = [iy1, iy1, iy0, iy0]
        corner_ix = [ix1, ix0, ix1, ix0]

        x = keras.ops.pad(
            x,
            ((0, 0), (self.ph, self.ph), (self.pw, self.pw), (0, 0)),
        )
        x_flat = keras.ops.reshape(x, (bs * ih_pad * iw_pad, ic))
        batch_index = (
            keras.ops.arange(bs, dtype="int32")[:, None, None, None]
            * (ih_pad * iw_pad)
        )
        map_all = keras.ops.zeros((bs, ih, iw, self.ks, ic), dtype=x.dtype)
        for corner in range(4):
            indices = (
                keras.ops.cast(corner_iy[corner], "int32") * iw_pad
                + keras.ops.cast(corner_ix[corner], "int32")
                + batch_index
            )
            gathered = keras.ops.take(x_flat, indices, axis=0)
            weight = keras.ops.cast(weights[corner], gathered.dtype)
            map_all = map_all + gathered * weight[..., None]

        map_all = keras.ops.reshape(map_all, (bs * ih * iw, self.ks * ic))
        final_kernel = keras.ops.reshape(
            keras.ops.cast(self.kernel, map_all.dtype),
            (self.ks * ic, self.filters),
        )
        output = keras.ops.matmul(map_all, final_kernel)
        output = keras.ops.reshape(output, (bs, ih, iw, self.filters))
        if self.use_bias:
            output = output + keras.ops.cast(self.bias, output.dtype)
        return self.activation(output)

    def call(self, inputs, training=None):
        del training
        if self.use_custom_offset:
            x, offset = tuple(inputs)
        else:
            x = offset = inputs
        return self._forward(x, offset)

    def compute_output_shape(self, input_shape):
        if self.use_custom_offset:
            input_shape = input_shape[0]
        return tuple(input_shape[:-1]) + (self.filters,)

    def get_config(self):
        config = {
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "dilation_rate": self.dilation,
            "use_bias": self.use_bias,
            "kernel_initializer": self.kernel_initializer,
            "bias_initializer": self.bias_initializer,
            "kernel_regularizer": self.kernel_regularizer,
            "bias_regularizer": self.bias_regularizer,
            "use_custom_offset": self.use_custom_offset,
            "activation": keras.activations.serialize(self.activation),
            "use_jit_compile": self.use_jit_compile,
        }
        return {**super().get_config(), **config}
