# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import os

import keras

from iseg.utils.keras_ops import set_bn_epsilon, set_bn_momentum, set_weight_decay


K3_POSTFIX = "ckpt.weights.h5"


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
    def __init__(
        self,
        model: keras.Model,
        checkpoint_dir,
        max_to_keep=20,
        force_use_keras2=False,
    ):
        if force_use_keras2:
            raise ValueError("Keras 2 checkpoints are not supported by the JAX runtime")
        self.model = model
        self.checkpoint_dir = checkpoint_dir
        self.max_to_keep = max_to_keep
        self.__optimizer = None
        self._pending_checkpoint = None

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

    def _find_latest_checkpoint(self, checkpoint_dir=None):
        checkpoint_dir = checkpoint_dir or self.checkpoint_dir
        if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
            return None

        step_dirs = [
            name
            for name in os.listdir(checkpoint_dir)
            if name.isdigit() and os.path.isdir(os.path.join(checkpoint_dir, name))
        ]
        if step_dirs:
            return checkpoint_dir

        files = [
            os.path.join(checkpoint_dir, name)
            for name in os.listdir(checkpoint_dir)
            if name.endswith(".weights.h5")
        ]
        if not files:
            return None
        return max(files, key=os.path.getmtime)

    def _is_orbax_checkpoint(self, path):
        return os.path.isdir(path) and any(
            name.isdigit() and os.path.isdir(os.path.join(path, name))
            for name in os.listdir(path)
        )

    def restore_checkpoint(self):
        latest_checkpoint = self._find_latest_checkpoint()
        if latest_checkpoint is None:
            return None

        if self._is_orbax_checkpoint(latest_checkpoint) and not self.model.compiled:
            self._pending_checkpoint = latest_checkpoint
            print(f"Orbax restore deferred until model.compile: {latest_checkpoint}")
            return latest_checkpoint

        print(f"Loading checkpoint {latest_checkpoint}")
        self.model.load_weights(latest_checkpoint)
        self._pending_checkpoint = None
        return latest_checkpoint

    def restore_pending_checkpoint(self):
        if self._pending_checkpoint is None:
            return None
        return self.restore_checkpoint()

    def create_checkpoint_callback(self, save_freq="epoch"):
        if self.checkpoint_dir is None:
            return None
        return keras.callbacks.OrbaxCheckpoint(
            directory=self.checkpoint_dir,
            save_freq=save_freq,
            save_weights_only=False,
            save_on_background=True,
            max_to_keep=self.max_to_keep,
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
        callback.on_epoch_end(step, logs={})
        callback.wait_until_finished()
        callback.on_train_end()
        return self.checkpoint_dir

    def save_checkpoint_keras3(self, checkpoint_dir=None):
        if checkpoint_dir is not None:
            original_dir = self.checkpoint_dir
            self.checkpoint_dir = checkpoint_dir
            try:
                return self.save_checkpoint()
            finally:
                self.checkpoint_dir = original_dir
        return self.save_checkpoint()

    def restore_checkpoint_keras3(self):
        return self.restore_checkpoint()

    def get_checkpoint_list_keras3(self, checkpoint_dir=None):
        checkpoint_dir = checkpoint_dir or self.checkpoint_dir
        if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
            return []
        return [
            name
            for name in os.listdir(checkpoint_dir)
            if name.endswith(".weights.h5")
        ]

    def get_lastest_checkpoint_keras3(self, checkpoint_dir=None):
        latest = self._find_latest_checkpoint(checkpoint_dir)
        if latest is None:
            return None
        return os.path.basename(latest)
