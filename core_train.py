# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import math

import jax
import keras
import tensorflow as tf

from iseg.callbacks.ckpt_saver import CheckpointSaver
from iseg.callbacks.time_callback import TimeCallback
from iseg.callbacks.model_callback import ModelCallback
from iseg.distribution.model_parallel import validate_batch_size_for_distribution
from iseg.utils.model_utils import create_compiled_model


class CoreTrain:
    def __init__(
        self,
        model_helper,
        train_dataset,
        val_dataset=None,
        val_image_count=0,
        use_tpu=False,
        use_tpu_pod=False,
        use_data_shared_policy_for_train=True,
        use_data_shared_policy_for_val=True,
        training_adapters=None,
    ):
        self.model_helper = model_helper
        self.training_dataset = train_dataset
        self.val_dataset = val_dataset
        self.val_image_count = val_image_count
        self.use_tpu = use_tpu
        self.use_tpu_pod = use_tpu_pod
        self.use_data_shared_policy_for_train = use_data_shared_policy_for_train
        self.use_data_shared_policy_for_val = use_data_shared_policy_for_val
        self.training_adapters = [
            adapter for adapter in training_adapters or [] if adapter is not None
        ]
        if len(self.training_adapters) > 1:
            raise ValueError(
                "Multiple classification training adapters require source-specific pipelines"
            )
        self.training_adapter = (
            self.training_adapters[0] if self.training_adapters else None
        )
        self.loss_config = (
            self.training_adapter.loss_config
            if self.training_adapter is not None
            else None
        )

    def create_trainable_model(
        self,
        num_class,
        ignore_label=255,
        class_weights=None,
        batch_size=1,
        epoch_steps=1000,
        initial_epoch=0,
        jit_compile=None,
        reset_optimizer=False,
    ):
        model = self.model_helper.model
        optimizer = self.model_helper.optimizer
        if getattr(model, "forward_xla", False):
            jit_compile = False
        return create_compiled_model(
            model=model,
            num_class=num_class,
            ignore_label=ignore_label,
            class_weights=class_weights,
            batch_size=batch_size,
            epoch_steps=epoch_steps,
            initial_epoch=initial_epoch,
            jit_compile=jit_compile,
            optimizer=optimizer,
            reset_optimizer=reset_optimizer,
            loss_config=self.loss_config,
        )

    def train(
        self,
        distribute_strategy,
        num_class=21,
        ignore_label=255,
        class_weights=None,
        batch_size=1,
        eval_batch_size=None,
        shuffle_rate=100,
        epoch_steps=1000,
        initial_epoch=0,
        train_epoches=30,
        tensorboard_dir="tensorboard",
        use_profiler=False,
        verbose=1,
        validation_freq=1,
        jit_compile=None,
        reset_optimizer=False,
    ):
        if eval_batch_size is None:
            eval_batch_size = batch_size

        with distribute_strategy.scope():
            model = self.create_trainable_model(
                num_class,
                ignore_label=ignore_label,
                class_weights=class_weights,
                batch_size=batch_size,
                epoch_steps=epoch_steps,
                initial_epoch=initial_epoch,
                jit_compile=jit_compile,
                reset_optimizer=reset_optimizer,
            )
            self.model_helper.restore_pending_checkpoint(
                resume_checkpoint_step=not reset_optimizer,
                restore_training_state=not reset_optimizer,
                epoch_steps=epoch_steps,
            )
            if initial_epoch != -1 and model.optimizer is not None:
                model.optimizer.iterations.assign(epoch_steps * initial_epoch)

        if initial_epoch == -1:
            initial_epoch = int(model.optimizer.iterations.value) // epoch_steps

        train_ds = self.prepare_train_dataset(model, batch_size, shuffle_rate)
        if self.val_dataset is not None:
            validate_batch_size_for_distribution(
                distribute_strategy, eval_batch_size
            )
        eval_ds = self.prepare_val_dataset(model, eval_batch_size)
        model_callbacks = []
        if jax.process_index() == 0:
            model_callbacks.append(
                keras.callbacks.TensorBoard(
                    log_dir=tensorboard_dir,
                    histogram_freq=0,
                    write_images=False,
                    profile_batch=(
                        0
                        if not use_profiler
                        else (int(epoch_steps * 0.1), int(epoch_steps * 0.1) + 2)
                    ),
                )
            )
        checkpoint_saver = self.model_helper.create_checkpoint_callback(
            save_freq="epoch"
        )
        if checkpoint_saver is not None:
            model_callbacks.append(checkpoint_saver)
        model_callbacks.extend([ModelCallback(model), TimeCallback()])
        val_steps = (
            None if eval_ds is None else int(math.ceil(self.val_image_count / eval_batch_size))
        )

        return model.fit(
            train_ds,
            epochs=train_epoches,
            validation_data=eval_ds,
            shuffle=False,
            callbacks=model_callbacks,
            initial_epoch=initial_epoch,
            steps_per_epoch=epoch_steps,
            validation_steps=val_steps,
            verbose=verbose,
            validation_freq=validation_freq,
        )

    def prepare_train_dataset(self, model, batch_size=1, shuffle_rate=100):
        ds = self.training_dataset
        if self.training_adapter is None:
            ds = self.handle_custom_dataprocess(ds, model)
        ds = ds.shuffle(shuffle_rate)
        ds = ds.repeat()
        ds = ds.batch(batch_size, drop_remainder=True)
        if self.training_adapter is not None:
            post_batch_fn = self.training_adapter.create_post_batch_augment(
                num_class=model.num_class
            )
            ds = ds.map(
                post_batch_fn,
                num_parallel_calls=tf.data.experimental.AUTOTUNE,
            )
            ds = self.handle_custom_dataprocess(ds, model)
        else:
            ds = self._maybe_apply_post_batch_augment(ds, model)
        ds = self.data_based_shard_policy(
            ds, self.use_data_shared_policy_for_train
        )
        return ds.prefetch(tf.data.experimental.AUTOTUNE)

    def prepare_val_dataset(self, model, batch_size=1):
        if self.val_dataset is None:
            return None
        ds = self.handle_custom_dataprocess(self.val_dataset, model)
        ds = ds.repeat()
        ds = ds.batch(batch_size, drop_remainder=False)
        ds = self.data_based_shard_policy(ds, self.use_data_shared_policy_for_val)
        return ds.prefetch(tf.data.experimental.AUTOTUNE)

    def data_based_shard_policy(self, ds, use_data_shared_policy=True):
        del use_data_shared_policy
        return ds

    def handle_custom_dataprocess(self, ds, model):
        custom_data_process = getattr(model, "inputs_process", None)
        if custom_data_process is not None and callable(custom_data_process):
            ds = ds.map(
                custom_data_process,
                num_parallel_calls=tf.data.experimental.AUTOTUNE,
            )
        return ds

    def _maybe_apply_post_batch_augment(self, ds, model):
        post_batch_fn = getattr(model, "post_batch_augment", None)
        if post_batch_fn is None:
            return ds

        element_spec = ds.element_spec
        if not isinstance(element_spec, (tuple, list)) or len(element_spec) < 2:
            return ds
        label_spec = element_spec[1]
        if not isinstance(label_spec, tf.TensorSpec):
            return ds
        if label_spec.shape.rank is not None and label_spec.shape.rank >= 3:
            print("Skip post-batch augment: detected segmentation-style labels")
            return ds

        print("Apply post-batch augment")
        return ds.map(
            post_batch_fn,
            num_parallel_calls=tf.data.experimental.AUTOTUNE,
        )
