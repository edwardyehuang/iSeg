# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras
import orbax.checkpoint.experimental.v1 as ocp


class OrbaxTrainingCheckpoint(keras.callbacks.OrbaxCheckpoint):
    def __init__(self, directory, save_freq="epoch", max_to_keep=1):
        super().__init__(
            directory=directory,
            save_freq=save_freq,
            save_weights_only=False,
            save_on_background=False,
            max_to_keep=max_to_keep,
        )

    def _save_checkpoint(self, step, logs=None):
        del logs
        with ocp.Context():
            self.checkpointer.save_checkpointables(
                step, {"pytree": self.model.get_state_tree()}
            )
