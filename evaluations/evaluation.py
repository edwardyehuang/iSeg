# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras
import numpy as np
import tensorflow as tf

from tqdm import tqdm

from iseg.core_model import SegFoundation
from iseg.losses.catecrossentropy_ignore_label import catecrossentropy_ignore_label_loss
from iseg.metrics.mean_iou import MeanIOU
from iseg.metrics.seg_metric_wrapper import SegMetricWrapper


def _get_main_prediction(model, predictions):
    if isinstance(predictions, dict):
        output_key = model._index_to_output_key(0)
        if output_key not in predictions:
            raise ValueError(f"Model output does not contain main output {output_key!r}")
        return predictions[output_key]
    if isinstance(predictions, (list, tuple)):
        if not predictions:
            raise ValueError("Model returned no predictions")
        return predictions[0]
    return predictions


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
    pre_compute_fns=[],
):
    if not isinstance(model, SegFoundation):
        raise TypeError("model must inherit from SegFoundation")

    ds = prepare_dataset(
        distribute_strategy, data, batch_size, val_image_count=val_image_count
    )
    processed_count = 0

    with distribute_strategy.scope():
        loss_func = catecrossentropy_ignore_label_loss(
            num_class=num_class,
            ignore_label=ignore_label,
            batch_size=batch_size,
            reduction=False,
        )
        loss_metrics = keras.metrics.Mean("loss")
        iou_metrics = SegMetricWrapper(
            MeanIOU(num_class),
            num_class=num_class,
            ignore_label=ignore_label,
            name="IOU",
        )
        for pre_compute_fn in pre_compute_fns or []:
            iou_metrics.add_pre_compute_fn(pre_compute_fn)

        print(f"Current image format = {keras.backend.image_data_format()}")
        progress_total = val_image_count if val_image_count > 0 else None
        with tqdm(total=progress_total) as pbar:
            for inputs in ds:
                eval_step(
                    inputs,
                    model,
                    scale_rates,
                    flip,
                    loss_func,
                    loss_metrics,
                    [iou_metrics],
                    distribute_strategy,
                )
                current_batch_size = int(inputs[0].shape[0])
                processed_count += current_batch_size
                pbar.update(current_batch_size)
                loss_result = float(np.asarray(loss_metrics.result()))
                iou_result = float(np.asarray(iou_metrics.result()))
                pbar.set_description(
                    "Processed : {:}, current loss = {:4f}, current IOU = {:.2f} %".format(
                        processed_count, loss_result, iou_result * 100
                    )
                )

        mean_loss = float(np.asarray(loss_metrics.result()))
        mean_iou = float(np.asarray(iou_metrics.result()))
        per_class_iou, num_valid_entries = iou_metrics.metric.per_class_result()

        print("-----------------------------------------------")
        print(f"Mean loss on val set : {mean_loss}")
        print(f"Mean IoU on val set : {mean_iou}")
        print("-----------------------------------------------")
        print("Per-class IoU on val set :")
        print(np.asarray(per_class_iou))
        print(f"Valid class count : {int(np.asarray(num_valid_entries))}")

        loss_metrics.reset_state()
        iou_metrics.reset_state()

    return mean_iou


def eval_step(
    ds_inputs,
    model: SegFoundation,
    scale_rates,
    flip,
    loss_func,
    loss_metrics,
    mertics,
    distribute_strategy,
):
    images, labels = ds_inputs
    with distribute_strategy.scope():
        predictions = model.inference_with_multi_scales(
            images,
            training=False,
            scale_rates=scale_rates,
            flip=flip,
        )
        predictions = _get_main_prediction(model, predictions)
        loss = loss_func(labels, predictions)
        loss_metrics.update_state(loss)
        for metric in mertics:
            metric.update_state(labels, predictions)
    return loss


def prepare_dataset(distribute_strategy, data, batch_size=16, val_image_count=0):
    del distribute_strategy, val_image_count
    return data.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)
