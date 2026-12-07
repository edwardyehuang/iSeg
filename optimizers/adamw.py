import keras

from iseg.optimizers.common import learning_rate_for_variable, replace_nan_gradients


@keras.saving.register_keras_serializable(package="iseg")
class AdamW_EXT(keras.optimizers.AdamW):
    def update_step(self, gradient, variable, learning_rate):
        super().update_step(
            gradient,
            variable,
            learning_rate_for_variable(learning_rate, variable),
        )

    def _clip_gradients(self, grads):
        return super()._clip_gradients(replace_nan_gradients(grads))
