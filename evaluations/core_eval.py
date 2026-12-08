# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras
import numpy as np
import tensorflow as tf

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
    losses = []
    iterator = iter(ds)
    for step in range(steps):
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(next(iterator))
        x = tf.nest.map_structure(np.asarray, x)
        y = tf.nest.map_structure(np.asarray, y)
        if sample_weight is not None:
            sample_weight = tf.nest.map_structure(np.asarray, sample_weight)
        for callback in callbacks:
            callback.on_test_batch_begin(step, {})

        y_pred = model.predict_on_batch(x)
        if isinstance(y_pred, dict) and not isinstance(y, (dict, list, tuple)):
            loss_y = {key: y for key in y_pred}
        elif isinstance(y_pred, (list, tuple)) and not isinstance(y, (list, tuple)):
            loss_y = [y for _ in y_pred]
        else:
            loss_y = y
        loss = model.compute_loss(
            x, loss_y, y_pred, sample_weight=sample_weight, training=False
        )
        losses.append(float(np.asarray(loss)))

        if step + 1 == steps:
            _request_finalize(metrics)
        logs = model.compute_metrics(x, y, y_pred, sample_weight=sample_weight)
        logs["loss"] = loss
        float_logs = _float_logs(logs)
        progress.update(step + 1, list(float_logs.items()))
        for callback in callbacks:
            callback.on_test_batch_end(step, float_logs)

    results = _float_logs(model.get_metrics_result())
    results["loss"] = float(np.mean(losses))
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
    if panoptic_eval:
        metrics_config = model.custom_metrics(num_class, ignore_label)
        _add_pre_compute_fns(metrics_config, pre_compute_fns)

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
            model_helper.restore_pending_checkpoint()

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
            metrics_config,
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
