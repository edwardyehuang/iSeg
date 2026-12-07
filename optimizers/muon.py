import jax
import keras

from iseg.optimizers.common import learning_rate_for_variable, replace_nan_gradients


def _matrix_transpose(x):
    ndim = len(x.shape)
    axes = list(range(ndim - 2)) + [ndim - 1, ndim - 2]
    return keras.ops.transpose(x, axes=axes)


def _matmul(lhs, rhs):
    return jax.lax.dot(lhs, rhs, precision=jax.lax.Precision.HIGHEST)


def zeropower_via_newtonschulz5(G, steps=5):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G
    transpose = False
    if X.shape[-2] > X.shape[-1]:
        X = _matrix_transpose(X)
        transpose = True
    X = X / (
        keras.ops.sqrt(
            keras.ops.sum(keras.ops.square(X), axis=(-2, -1), keepdims=True)
        )
        + 1e-7
    )
    for _ in range(steps):
        A = _matmul(X, _matrix_transpose(X))
        B = b * A + c * _matmul(A, A)
        X = a * X + _matmul(B, X)
    if transpose:
        X = _matrix_transpose(X)
    return X


def _serialize_learning_rate(value):
    if isinstance(value, keras.optimizers.schedules.LearningRateSchedule):
        return keras.optimizers.schedules.serialize(value)
    return value


def _deserialize_learning_rate(value):
    if isinstance(value, dict):
        return keras.optimizers.schedules.deserialize(value)
    return value


@keras.saving.register_keras_serializable(package="iseg")
class Muon_EXT(keras.optimizers.Optimizer):
    def __init__(
        self,
        lr=0.02,
        weight_decay=0.0,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        adamw_lr=3e-4,
        adamw_beta_1=0.9,
        adamw_beta_2=0.95,
        adamw_weight_decay=0.01,
        adamw_epsilon=1e-8,
        clipnorm=None,
        clipvalue=None,
        global_clipnorm=None,
        name="Muon_EXT",
        **kwargs,
    ):
        super().__init__(
            learning_rate=lr,
            weight_decay=weight_decay,
            clipnorm=clipnorm,
            clipvalue=clipvalue,
            global_clipnorm=global_clipnorm,
            name=name,
            **kwargs,
        )
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.adamw_lr = adamw_lr
        self.adamw_beta_1 = adamw_beta_1
        self.adamw_beta_2 = adamw_beta_2
        self.adamw_weight_decay = adamw_weight_decay
        self.adamw_epsilon = adamw_epsilon

    def build(self, variables):
        super().build(variables)
        if hasattr(self, "_muon_momentums"):
            return
        self._muon_momentums = [None] * len(variables)
        self._adamw_momentums = [None] * len(variables)
        self._adamw_velocities = [None] * len(variables)
        self._is_muon = []
        for index, variable in enumerate(variables):
            if len(variable.shape) >= 2:
                self._muon_momentums[index] = self.add_variable_from_reference(
                    variable, "muon_momentum"
                )
                self._is_muon.append(True)
            else:
                self._adamw_momentums[index] = self.add_variable_from_reference(
                    variable, "adamw_momentum"
                )
                self._adamw_velocities[index] = self.add_variable_from_reference(
                    variable, "adamw_velocity"
                )
                self._is_muon.append(False)

    def update_step(self, gradient, variable, learning_rate):
        index = self._get_variable_index(variable)
        if self._is_muon[index]:
            self._muon_update_step(gradient, variable, learning_rate, index)
        else:
            self._adamw_update_step(gradient, variable, learning_rate, index)

    def _muon_update_step(self, gradient, variable, learning_rate, index):
        lr = learning_rate_for_variable(learning_rate, variable)
        gradient = keras.ops.cast(gradient, variable.dtype)
        momentum = keras.ops.cast(self.momentum, variable.dtype)
        m = self._muon_momentums[index]

        self.assign(m, m + (gradient - m) * (1.0 - momentum))
        if self.nesterov:
            update = gradient + momentum * (m - gradient)
        else:
            update = m

        original_shape = keras.ops.shape(update)
        rank = len(update.shape)
        if rank > 2:
            update = keras.ops.reshape(update, [-1, update.shape[-1]])

        update = zeropower_via_newtonschulz5(update, steps=self.ns_steps)
        rows = keras.ops.cast(update.shape[-2], update.dtype)
        cols = keras.ops.cast(update.shape[-1], update.dtype)
        scale = keras.ops.sqrt(keras.ops.maximum(1.0, rows / cols))
        update = update * scale

        if rank > 2:
            update = keras.ops.reshape(update, original_shape)
        self.assign_sub(variable, update * lr)

    def _adamw_learning_rate(self, learning_rate, dtype):
        if self.adamw_lr is self.lr:
            lr = learning_rate
        elif isinstance(
            self.adamw_lr, keras.optimizers.schedules.LearningRateSchedule
        ):
            lr = self.adamw_lr(self.iterations)
        elif callable(self.adamw_lr):
            lr = self.adamw_lr()
        else:
            lr = self.adamw_lr
        return keras.ops.cast(lr, dtype)

    def _adamw_update_step(self, gradient, variable, learning_rate, index):
        lr = self._adamw_learning_rate(learning_rate, variable.dtype)
        lr = learning_rate_for_variable(lr, variable)
        gradient = keras.ops.cast(gradient, variable.dtype)
        local_step = keras.ops.cast(self.iterations + 1, variable.dtype)
        beta_1_power = keras.ops.power(
            keras.ops.cast(self.adamw_beta_1, variable.dtype), local_step
        )
        beta_2_power = keras.ops.power(
            keras.ops.cast(self.adamw_beta_2, variable.dtype), local_step
        )

        m = self._adamw_momentums[index]
        v = self._adamw_velocities[index]
        alpha = lr * keras.ops.sqrt(1.0 - beta_2_power) / (1.0 - beta_1_power)

        self.assign(m, m + (gradient - m) * (1.0 - self.adamw_beta_1))
        self.assign(
            v,
            v + (keras.ops.square(gradient) - v) * (1.0 - self.adamw_beta_2),
        )
        self.assign_sub(
            variable,
            (m * alpha) / (keras.ops.sqrt(v) + self.adamw_epsilon),
        )

    def _apply_weight_decay(self, variables):
        for variable in variables:
            if not self._use_weight_decay(variable):
                continue
            index = self._get_variable_index(variable)
            if self._is_muon[index]:
                weight_decay = self.weight_decay
                lr = keras.ops.cast(self.learning_rate, variable.dtype)
            else:
                weight_decay = self.adamw_weight_decay
                lr = self._adamw_learning_rate(self.learning_rate, variable.dtype)
            if weight_decay is None:
                continue
            wd = keras.ops.cast(weight_decay, variable.dtype)
            self.assign_sub(variable, variable * wd * lr)

    def _clip_gradients(self, grads):
        return super()._clip_gradients(replace_nan_gradients(grads))

    def get_config(self):
        config = super().get_config()
        config.pop("learning_rate", None)
        config.update(
            {
                "lr": _serialize_learning_rate(self.lr),
                "weight_decay": self.weight_decay,
                "momentum": self.momentum,
                "nesterov": self.nesterov,
                "ns_steps": self.ns_steps,
                "adamw_lr": _serialize_learning_rate(self.adamw_lr),
                "adamw_beta_1": self.adamw_beta_1,
                "adamw_beta_2": self.adamw_beta_2,
                "adamw_weight_decay": self.adamw_weight_decay,
                "adamw_epsilon": self.adamw_epsilon,
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        config = config.copy()
        config["lr"] = _deserialize_learning_rate(config["lr"])
        config["adamw_lr"] = _deserialize_learning_rate(config["adamw_lr"])
        return cls(**config)
