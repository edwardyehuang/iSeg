# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras
import orbax.checkpoint.experimental.v1 as ocp
import tensorflow as tf

from iseg.callbacks.orbax_checkpoint import (
    OrbaxTrainingCheckpoint,
    model_state_is_fully_replicated,
)
from iseg.saver.orbax_saver import load_orbax_state
from iseg.utils.keras_ops import set_bn_epsilon, set_bn_momentum, set_weight_decay


def _isdir(path):
    return tf.io.gfile.isdir(path)


def _listdir(path):
    return tf.io.gfile.listdir(path)


def _join(*parts):
    return tf.io.gfile.join(*parts)


def model_common_setup(
    model,
    restore_checkpoint=True,
    checkpoint_dir=None,
    max_checkpoints_to_keep=1,
    weight_decay=None,
    decay_norm_vars=False,
    bn_epsilon=None,
    bn_momentum=None,
    backbone_bn_momentum=None,
    inference_sliding_window_size=None,
    build_input_size=None,
):
    model.inference_sliding_window_size = inference_sliding_window_size
    model_helper = ModelHelper(model, checkpoint_dir, max_checkpoints_to_keep)

    if restore_checkpoint:
        if not model.built and build_input_size is not None:
            model(keras.ops.ones((1, *build_input_size, 3)))
        model_helper.restore_checkpoint()
    if weight_decay is not None and weight_decay > 0:
        set_weight_decay(model_helper.model, weight_decay, decay_norm_vars)
    if bn_epsilon is not None:
        set_bn_epsilon(model_helper.model, bn_epsilon)
    if bn_momentum is not None:
        set_bn_momentum(model_helper.model, bn_momentum)
    if backbone_bn_momentum is not None and hasattr(model_helper.model, "backbone"):
        set_bn_momentum(model_helper.model.backbone, backbone_bn_momentum)
    return model_helper


class ModelHelper:
    def __init__(self, model: keras.Model, checkpoint_dir, max_to_keep=20):
        self.model = model
        self.checkpoint_dir = checkpoint_dir
        self.max_to_keep = max_to_keep
        self.__optimizer = None
        self._pending_checkpoint = None
        self._checkpoint_step = None
        self._weights_only = False
        self._resume_checkpoint_step = True

    def set_optimizer(self, optimizer):
        self.__optimizer = optimizer

    @property
    def optimizer(self):
        if self.__optimizer is None:
            raise ValueError("The optimizer is None")
        return self.__optimizer

    def print_trackable_variables(self, items=None):
        del items
        for variable in self.model.variables:
            print(f"{variable.path}: {variable.shape} {variable.dtype}")

    def _latest_orbax_step_dir(self, checkpoint_dir):
        steps = [
            int(name.rstrip("/"))
            for name in _listdir(checkpoint_dir)
            if name.rstrip("/").isdigit() and _isdir(_join(checkpoint_dir, name))
        ]
        if not steps:
            return None
        return _join(checkpoint_dir, str(max(steps)))

    def _find_latest_checkpoint(self, checkpoint_dir=None):
        checkpoint_dir = checkpoint_dir or self.checkpoint_dir
        if not checkpoint_dir or not _isdir(checkpoint_dir):
            return None
        if self._latest_orbax_step_dir(checkpoint_dir) is None:
            return None
        return checkpoint_dir

    def _orbax_has_optimizer_state(self, checkpoint_dir):
        step_dir = self._latest_orbax_step_dir(checkpoint_dir)
        metadata = ocp.metadata(step_dir, checkpointable_name="pytree").metadata
        return "optimizer_variables" in metadata

    def _restore_weights_only_iterations(self, epoch_steps):
        iterations_per_epoch = 1 if epoch_steps is None else epoch_steps
        self.model.optimizer.iterations.assign(
            self._checkpoint_step * iterations_per_epoch
        )

    def restore_checkpoint(self, restore_training_state=True, epoch_steps=None):
        latest_checkpoint = self._find_latest_checkpoint()
        if latest_checkpoint is None:
            return None

        has_optimizer_state = self._orbax_has_optimizer_state(latest_checkpoint)
        if not self.model.compiled and has_optimizer_state:
            self._pending_checkpoint = latest_checkpoint
            print(f"Orbax restore deferred until model.compile: {latest_checkpoint}")
            return latest_checkpoint

        if not self.model.compiled:
            self.model.compile(
                optimizer=keras.optimizers.SGD(
                    learning_rate=0.0, name="orbax_weights_restore"
                ),
                loss="mse",
            )

        if has_optimizer_state and not self.model.optimizer.built:
            self.model.optimizer.build(self.model.trainable_variables)

        step_dir = self._latest_orbax_step_dir(latest_checkpoint)
        print(f"Loading checkpoint {latest_checkpoint}")
        load_orbax_state(
            self.model, step_dir, restore_training_state=restore_training_state
        )
        self._checkpoint_step = int(step_dir.rsplit("/", 1)[-1])
        self._weights_only = not has_optimizer_state
        self._pending_checkpoint = None
        if self._weights_only and self._resume_checkpoint_step:
            self._restore_weights_only_iterations(epoch_steps)
        return latest_checkpoint

    def restore_pending_checkpoint(
        self,
        resume_checkpoint_step=True,
        restore_training_state=True,
        epoch_steps=None,
    ):
        self._resume_checkpoint_step = resume_checkpoint_step
        if self._pending_checkpoint is not None:
            return self.restore_checkpoint(
                restore_training_state=restore_training_state,
                epoch_steps=epoch_steps,
            )
        if (
            resume_checkpoint_step
            and self._weights_only
            and self._checkpoint_step is not None
        ):
            self._restore_weights_only_iterations(epoch_steps)
        return None

    def create_checkpoint_callback(self, save_freq="epoch"):
        if self.checkpoint_dir is None:
            return None
        return OrbaxTrainingCheckpoint(
            directory=self.checkpoint_dir,
            save_freq=save_freq,
            max_to_keep=self.max_to_keep,
            initial_step=self._checkpoint_step or 0,
            primary_process_only=model_state_is_fully_replicated(self.model),
        )

    def save_checkpoint(self):
        callback = self.create_checkpoint_callback()
        if callback is None:
            print("No checkpoint dir specified, skip saving checkpoint")
            return None

        callback.set_model(self.model)
        step = 0
        if self.model.optimizer is not None:
            step = int(self.model.optimizer.iterations.value)
        callback._save_checkpoint(step=step, logs={})
        callback.wait_until_finished()
        callback.on_train_end()
        return self.checkpoint_dir
