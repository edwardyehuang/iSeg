# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import jax
import keras
import orbax.checkpoint as ocp
import tensorflow as tf
from orbax.checkpoint import options as ocp_options


def model_state_is_fully_replicated(model):
    return all(
        not isinstance(value, jax.Array) or value.is_fully_replicated
        for value in jax.tree_util.tree_leaves(model.get_state_tree())
    )


def _create_primary_checkpointer():
    multiprocessing_options = ocp_options.MultiprocessingOptions(
        active_processes={0}
    )
    handler = ocp.CompositeCheckpointHandler(
        pytree=ocp.PyTreeCheckpointHandler(
            multiprocessing_options=multiprocessing_options
        ),
        composite_options=ocp.CompositeOptions(
            multiprocessing_options=multiprocessing_options
        ),
    )
    return ocp.Checkpointer(
        handler, multiprocessing_options=multiprocessing_options
    )


class OrbaxTrainingCheckpoint(keras.callbacks.OrbaxCheckpoint):
    def __init__(
        self,
        directory,
        save_freq="epoch",
        max_to_keep=1,
        initial_step=0,
        primary_process_only=False,
    ):
        self.initial_step = initial_step or 0
        self.primary_process_only = primary_process_only
        self._primary_checkpointer = (
            _create_primary_checkpointer()
            if primary_process_only and jax.process_index() == 0
            else None
        )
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
        if self.primary_process_only:
            if jax.process_index() != 0:
                return
            state_tree = jax.device_get(self.model.get_state_tree())
            step_directory = tf.io.gfile.join(self.directory, str(step))
            self._primary_checkpointer.save(
                step_directory,
                args=ocp.args.Composite(
                    pytree=ocp.args.PyTreeSave(state_tree)
                ),
            )
            saved = True
        else:
            saved = self.checkpointer.save_checkpointables(
                step, {"pytree": self.model.get_state_tree()}
            )
        if not saved:
            raise RuntimeError(
                f"Checkpoint save was skipped at step {step} in {self.directory}"
            )
        if self.primary_process_only:
            self._prune_checkpoints()
        if jax.process_index() == 0:
            print(f"Checkpoint is saved to {self.directory.rstrip('/')}/{step}")

    def _prune_checkpoints(self):
        if self.max_to_keep is None:
            return
        steps = sorted(
            int(name.rstrip("/"))
            for name in tf.io.gfile.listdir(self.directory)
            if name.rstrip("/").isdigit()
        )
        for step in steps[: -self.max_to_keep]:
            tf.io.gfile.rmtree(tf.io.gfile.join(self.directory, str(step)))
