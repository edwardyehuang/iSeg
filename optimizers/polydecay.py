# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


@keras.saving.register_keras_serializable(package="iseg")
class WarmUpPolyDecay(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(
        self,
        initial_learning_rate,
        decay_steps,
        end_learning_rate=0.0001,
        warmup_steps=0,
        warmup_learning_rate=1e-4,
        power=1.0,
        name=None,
    ):
        self.initial_learning_rate = initial_learning_rate
        self.decay_steps = decay_steps
        self.end_learning_rate = end_learning_rate
        self.power = power
        self.warmup_steps = warmup_steps
        self.warmup_learning_rate = warmup_learning_rate
        self.name = name

    def __call__(self, step):
        initial_learning_rate = keras.ops.convert_to_tensor(
            self.initial_learning_rate, dtype="float32"
        )
        end_learning_rate = keras.ops.cast(self.end_learning_rate, "float32")
        current_step = keras.ops.cast(step, "float32")
        max_steps = self.decay_steps - self.warmup_steps
        if max_steps <= 0:
            raise ValueError("decay_steps must be greater than warmup_steps")

        clamped_step = keras.ops.minimum(current_step, float(self.decay_steps))
        adjusted_step = keras.ops.maximum(
            clamped_step - self.warmup_steps, 0.0
        )
        warmup_rate = self.warmup_learning_rate
        if self.warmup_steps > 0:
            warmup_rate = (
                self.warmup_learning_rate
                + (initial_learning_rate - self.warmup_learning_rate)
                * clamped_step
                / self.warmup_steps
            )

        progress = adjusted_step / max_steps
        decay_rate = (
            initial_learning_rate - end_learning_rate
        ) * keras.ops.power(1.0 - progress, self.power) + end_learning_rate
        return keras.ops.where(
            step < self.warmup_steps, warmup_rate, decay_rate
        )

    def get_config(self):
        return {
            "initial_learning_rate": self.initial_learning_rate,
            "decay_steps": self.decay_steps,
            "end_learning_rate": self.end_learning_rate,
            "power": self.power,
            "warmup_steps": self.warmup_steps,
            "warmup_learning_rate": self.warmup_learning_rate,
            "name": self.name,
        }
