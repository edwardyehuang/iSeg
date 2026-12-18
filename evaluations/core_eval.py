# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras
import numpy as np
import tensorflow as tf
from keras.src.backend.jax.trainer import _data_to_jax_arrays_on_devices

from iseg.core_model import SegBase
from iseg.metrics.finalizable_metric import FinalizableMetric
from iseg.utils.model_utils import create_compiled_model


def _iter_metrics(metrics):
    if metrics is None:
        return
    if isinstance(metrics, dict):
        for value in metrics.values():
            yield from _iter_metrics(value)
        return
    if isinstance(metrics, (list, tuple)):
        for value in metrics:
            yield from _iter_metrics(value)
        return
    yield metrics
    nested = getattr(metrics, "metric", None)
    if nested is not None:
        yield from _iter_metrics(nested)


def _add_pre_compute_fns(metrics, pre_compute_fns):
    for metric in _iter_metrics(metrics):
        add_pre_compute = getattr(metric, "add_pre_compute_fn", None)
        if add_pre_compute is not None:
            for pre_compute_fn in pre_compute_fns or []:
                add_pre_compute(pre_compute_fn)


def _request_finalize(metrics):
    for metric in _iter_metrics(metrics):
        if isinstance(metric, FinalizableMetric):
            metric.request_finalize()


def _float_logs(logs):
    results = {}
    for name, value in logs.items():
        if isinstance(value, dict):
            results.update(_float_logs(value))
        else:
            results[name] = float(np.asarray(value))
    return results


def _update_panoptic_metrics(metrics, y_true, y_pred):
    for output_name, output_metrics in metrics.items():
        for metric in _iter_metrics(output_metrics):
            metric.update_state(y_true, y_pred[output_name])


def _panoptic_metrics_result(metrics):
    results = {}
    for output_name, output_metrics in metrics.items():
        for metric in _iter_metrics(output_metrics):
            result = metric.result()
            if isinstance(result, dict):
                results.update(result)
            else:
                results[f"{output_name}_{metric.name}"] = result
    return results


def _make_panoptic_test_function(model, output_names):
    def test_step(state, data):
        trainable_variables, non_trainable_variables, metrics_variables = state
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(data)
        loss, aux = model.compute_loss_and_updates(
            trainable_variables,
            non_trainable_variables,
            metrics_variables,
            x,
            y,
            sample_weight,
            training=False,
        )
        unscaled_loss, y_pred, non_trainable_variables, metrics_variables = aux
        logs, metrics_variables = model._update_metrics_variables(
            metrics_variables, unscaled_loss, x, y, y_pred, sample_weight
        )
        host_outputs = {name: y_pred[name] for name in output_names}
        state = (
            trainable_variables,
            non_trainable_variables,
            metrics_variables,
        )
        return logs, host_outputs, state

    out_shardings = None
    if (
        not model.run_eagerly
        and model.jit_compile
        and keras.distribution.distribution() is not None
    ):
        (
            trainable_shardings,
            non_trainable_shardings,
            _,
            metrics_shardings,
        ) = model._get_state_sharding_spec()
        state_shardings = (
            trainable_shardings,
            non_trainable_shardings,
            metrics_shardings,
        )
        out_shardings = (None, None, state_shardings)
    return model._make_function(test_step, out_shardings=out_shardings)


def _sync_panoptic_state(model):
    state = model._jax_state
    for name, references in (
        ("trainable_variables", model.trainable_variables),
        ("non_trainable_variables", model.non_trainable_variables),
        ("metrics_variables", model.metrics_variables),
    ):
        values = state.get(name)
        if values:
            for reference, value in zip(references, values):
                reference._direct_assign(value)
    model._jax_state_synced = True


class _FinalizePanopticMetrics(keras.callbacks.Callback):
    def on_test_batch_end(self, step, logs=None):
        steps = self.params.get("steps")
        if steps is None or step + 1 != steps:
            return
        _request_finalize(self.model.metrics)


def _evaluate_panoptic(
    model,
    ds,
    steps,
    metrics,
    additional_callbacks=None,
):
    if steps <= 0:
        raise ValueError("Panoptic evaluation requires at least one complete batch")

    callbacks = list(additional_callbacks or [])
    for callback in callbacks:
        callback.set_model(model)
        callback.set_params({"steps": steps, "verbose": 1})
        callback.on_test_begin({})

    progress = keras.utils.Progbar(steps, verbose=1)
    iterator = iter(ds)
    test_function = None

    def run_device_batch(data_batch):
        nonlocal test_function
        if test_function is None:
            model._symbolic_build(data_batch=data_batch)
            test_function = _make_panoptic_test_function(model, tuple(metrics))
        state = model._get_jax_state(
            trainable_variables=True,
            non_trainable_variables=True,
            metrics_variables=True,
            purge_model_variables=False,
        )
        model._jax_state_synced = False

        def data():
            yield data_batch

        logs, host_outputs, state = test_function(state, data())
        trainable_variables, non_trainable_variables, metrics_variables = state
        model._jax_state = {
            "trainable_variables": trainable_variables,
            "non_trainable_variables": non_trainable_variables,
            "metrics_variables": metrics_variables,
        }
        _sync_panoptic_state(model)
        return logs, host_outputs

    def process_host_batch(step, y, logs, host_outputs):
        for callback in callbacks:
            callback.on_test_batch_begin(step, {})
        host_outputs = tf.nest.map_structure(np.asarray, host_outputs)
        if step + 1 == steps:
            _request_finalize(metrics)
        _update_panoptic_metrics(metrics, y, host_outputs)
        logs.update(_panoptic_metrics_result(metrics))
        float_logs = _float_logs(logs)
        progress.update(step + 1, list(float_logs.items()))
        for callback in callbacks:
            callback.on_test_batch_end(step, float_logs)

    pending = None
    for step in range(steps):
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(next(iterator))
        x = tf.nest.map_structure(np.asarray, x)
        y = tf.nest.map_structure(np.asarray, y)
        if sample_weight is not None:
            sample_weight = tf.nest.map_structure(np.asarray, sample_weight)
        data_batch = _data_to_jax_arrays_on_devices((x, y, sample_weight))
        previous = pending
        logs, host_outputs = run_device_batch(data_batch)
        pending = (y, logs, host_outputs)
        if previous is not None:
            process_host_batch(step - 1, *previous)
    process_host_batch(steps - 1, *pending)

    results = _float_logs(model.get_metrics_result())
    results.update(_float_logs(_panoptic_metrics_result(metrics)))
    for callback in callbacks:
        callback.on_test_end(results)
    return results


def evaluate(
    distribute_strategy,
    model,
    data,
    batch_size,
    num_class,
    ignore_label=255,
    scale_rates=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
    flip=True,
    val_image_count=0,
    pre_compute_fns=None,
    additional_callbacks=None,
    model_helper=None,
    jit_compile=True,
):
    if not isinstance(model, SegBase):
        raise TypeError("model must inherit from SegBase")

    model.inference_configs.scale_rates = scale_rates
    model.inference_configs.flip = flip
    model.inference_configs.use_cpu_cache = False
    ds = prepare_dataset(distribute_strategy, data, batch_size)
    panoptic_eval = bool(getattr(model, "panoptic_eval", False))
    metrics_config = None
    panoptic_metrics = None
    if panoptic_eval:
        all_metrics = model.custom_metrics(num_class, ignore_label)
        _add_pre_compute_fns(all_metrics, pre_compute_fns)
        main_output = model._index_to_output_key(0)
        metrics_config = {main_output: all_metrics.get(main_output, [])}
        panoptic_metrics = {
            key: value for key, value in all_metrics.items() if key != main_output
        }

    with distribute_strategy.scope():
        model = create_compiled_model(
            model=model,
            num_class=num_class,
            ignore_label=ignore_label,
            batch_size=batch_size,
            jit_compile=jit_compile,
            metrics_config=metrics_config,
        )
        if model_helper is not None:
            model_helper.restore_pending_checkpoint(restore_training_state=False)

    if not panoptic_eval:
        _add_pre_compute_fns(model.metrics, pre_compute_fns)

    steps = val_image_count // batch_size
    print(
        f"Total eval steps = Total image count {val_image_count} "
        f"// batch size {batch_size} = {steps}"
    )
    if panoptic_eval:
        return _evaluate_panoptic(
            model,
            ds,
            steps,
            panoptic_metrics,
            additional_callbacks=additional_callbacks,
        )
    return model.evaluate(
        ds,
        verbose=1,
        steps=steps,
        callbacks=[
            _FinalizePanopticMetrics(),
            *(additional_callbacks or []),
        ],
        return_dict=True,
    )


def prepare_dataset(distribute_strategy, data, batch_size=16, val_image_count=0):
    del distribute_strategy, val_image_count
    ds = data.batch(batch_size, drop_remainder=True)
    return ds.prefetch(tf.data.experimental.AUTOTUNE)
