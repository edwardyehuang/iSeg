import keras


class GroupNormalization(keras.layers.Layer):
    def __init__(
        self,
        groups=32,
        axis=-1,
        epsilon=1e-3,
        center=True,
        scale=True,
        beta_initializer="zeros",
        gamma_initializer="ones",
        beta_regularizer=None,
        gamma_regularizer=None,
        beta_constraint=None,
        gamma_constraint=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.groups = groups
        self.axis = axis
        self.epsilon = epsilon
        self.center = center
        self.scale = scale
        self.beta_initializer = keras.initializers.get(beta_initializer)
        self.gamma_initializer = keras.initializers.get(gamma_initializer)
        self.beta_regularizer = keras.regularizers.get(beta_regularizer)
        self.gamma_regularizer = keras.regularizers.get(gamma_regularizer)
        self.beta_constraint = keras.constraints.get(beta_constraint)
        self.gamma_constraint = keras.constraints.get(gamma_constraint)

    def build(self, input_shape):
        if not isinstance(self.axis, int):
            raise ValueError("GroupNormalization axis must be an integer")
        axis = self.axis % len(input_shape)
        dim = input_shape[axis]
        if dim is None:
            raise ValueError(f"Axis {self.axis} must have a defined dimension")
        if self.groups == -1:
            self.groups = dim
        if self.groups <= 0 or dim < self.groups or dim % self.groups != 0:
            raise ValueError(
                f"groups={self.groups} must be positive and divide channels={dim}"
            )

        self._normalized_axis = axis
        self.input_spec = keras.layers.InputSpec(
            ndim=len(input_shape), axes={axis: dim}
        )
        if self.scale:
            self.gamma = self.add_weight(
                shape=(dim,),
                name="gamma",
                initializer=self.gamma_initializer,
                regularizer=self.gamma_regularizer,
                constraint=self.gamma_constraint,
            )
        else:
            self.gamma = None
        if self.center:
            self.beta = self.add_weight(
                shape=(dim,),
                name="beta",
                initializer=self.beta_initializer,
                regularizer=self.beta_regularizer,
                constraint=self.beta_constraint,
            )
        else:
            self.beta = None
        super().build(input_shape)

    def call(self, inputs):
        input_shape = tuple(inputs.shape)
        reshaped_inputs = self._reshape_into_groups(inputs)
        normalized_inputs = self._apply_normalization(
            reshaped_inputs, input_shape
        )
        return keras.ops.reshape(normalized_inputs, input_shape)

    def _reshape_into_groups(self, inputs):
        group_shape = list(inputs.shape)
        axis = self._normalized_axis
        group_shape[axis] = group_shape[axis] // self.groups
        group_shape.insert(axis, self.groups)
        return keras.ops.reshape(inputs, group_shape)

    def _apply_normalization(self, reshaped_inputs, input_shape):
        group_reduction_axes = list(range(1, len(reshaped_inputs.shape)))
        axis = -2 if self.axis == -1 else self._normalized_axis - 1
        group_reduction_axes.pop(axis)
        mean = keras.ops.mean(
            reshaped_inputs, axis=group_reduction_axes, keepdims=True
        )
        variance = keras.ops.var(
            reshaped_inputs, axis=group_reduction_axes, keepdims=True
        )
        gamma, beta = self._get_reshaped_weights(input_shape)
        normalized = (reshaped_inputs - mean) / keras.ops.sqrt(
            variance + self.epsilon
        )
        if gamma is not None:
            normalized = normalized * gamma
        if beta is not None:
            normalized = normalized + beta
        return normalized

    def _get_reshaped_weights(self, input_shape):
        broadcast_shape = self._create_broadcast_shape(input_shape)
        gamma = (
            keras.ops.reshape(self.gamma, broadcast_shape)
            if self.scale
            else None
        )
        beta = (
            keras.ops.reshape(self.beta, broadcast_shape)
            if self.center
            else None
        )
        return gamma, beta

    def _create_broadcast_shape(self, input_shape):
        broadcast_shape = [1] * len(input_shape)
        axis = self._normalized_axis
        broadcast_shape[axis] = input_shape[axis] // self.groups
        broadcast_shape.insert(axis, self.groups)
        return broadcast_shape

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = {
            "groups": self.groups,
            "axis": self.axis,
            "epsilon": self.epsilon,
            "center": self.center,
            "scale": self.scale,
            "beta_initializer": keras.initializers.serialize(self.beta_initializer),
            "gamma_initializer": keras.initializers.serialize(self.gamma_initializer),
            "beta_regularizer": keras.regularizers.serialize(self.beta_regularizer),
            "gamma_regularizer": keras.regularizers.serialize(self.gamma_regularizer),
            "beta_constraint": keras.constraints.serialize(self.beta_constraint),
            "gamma_constraint": keras.constraints.serialize(self.gamma_constraint),
        }
        return {**super().get_config(), **config}
