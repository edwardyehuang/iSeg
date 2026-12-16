# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras
import orbax.checkpoint.experimental.v1 as ocp


class OrbaxTrainingCheckpoint(keras.callbacks.OrbaxCheckpoint):
    def __init__(self, directory, save_freq="epoch", max_to_keep=1, initial_step=0):
        self.initial_step = initial_step or 0
        super().__init__(
            directory=directory,
            save_freq=save_freq,
            save_weights_only=False,
            save_on_background=False,
            max_to_keep=max_to_keep,
        )

    def set_model(self, model):
        super().set_model(model)
        self._total_batches_seen = max(self._total_batches_seen, self.initial_step)
        self._epochs_seen = 0

    def on_epoch_end(self, epoch, logs=None):
        if self.save_freq != "epoch":
            return super().on_epoch_end(epoch, logs)
        self._epochs_seen += 1
        self._save_checkpoint(
            step=self.initial_step + self._epochs_seen, logs=logs
        )

    def _save_checkpoint(self, step, logs=None):
        del logs
        with ocp.Context():
            saved = self.checkpointer.save_checkpointables(
                step, {"pytree": self.model.get_state_tree()}
            )
        if not saved:
            raise RuntimeError(
                f"Checkpoint save was skipped at step {step} in {self.directory}"
            )
        print(f"Checkpoint is saved to {self.directory.rstrip('/')}/{step}")
