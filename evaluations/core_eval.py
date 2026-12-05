# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import tensorflow as tf
import keras

from tqdm import tqdm

from iseg.metrics.mean_iou import MeanIOU
from iseg.metrics.finalizable_metric import FinalizableMetric

from iseg.core_model import SegFoundation

from iseg.losses.catecrossentropy_ignore_label import catecrossentropy_ignore_label_loss
from iseg.metrics.seg_metric_wrapper import SegMetricWrapper

from iseg.utils.model_utils import create_compiled_model


class _FinalizePanopticMetrics(keras.callbacks.Callback):
    """Requests AP finalization after the last eval batch.

    Keras already knows the total step count, so metrics do not need an
    image count or an attribute patched onto the model. At batch end all
    records are present and lazy metric containers are built, even when the
    evaluation consists of a single batch. Keras computes the final metric
    results after this callback.
    """

    def on_test_batch_end(self, step, logs=None):
        steps = self.params.get("steps")
        if steps is None or step + 1 != steps:
            return

        for metric in self.model.compiled_metrics.metrics:
            if isinstance(metric, FinalizableMetric):
                metric.request_finalize()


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
    additional_callbacks=None,
):

    if not isinstance(model, SegFoundation):
        raise ValueError("ALl model must based on SegFoundation")

    model.inference_configs.scale_rates = scale_rates
    model.inference_configs.flip = flip
    model.inference_configs.use_cpu_cache = True

    ds = prepare_dataset(distribute_strategy, data, batch_size, val_image_count=val_image_count, use_mesh=getattr(distribute_strategy, "_mesh", None) is not None)

    with distribute_strategy.scope():
        model : keras.Model = create_compiled_model(
            model=model,
            num_class=num_class,
            ignore_label=ignore_label,
            batch_size=batch_size,
            jit_compile=False,
        )

    print(f"Total eval steps = Total image count {val_image_count} // batch size {batch_size} = {val_image_count // batch_size}")

    model.evaluate(
        ds, 
        batch_size=batch_size, 
        verbose=1, 
        steps=val_image_count // batch_size,
        use_multiprocessing=True,
        workers=batch_size * 2,
        callbacks=[
            _FinalizePanopticMetrics(),
            *(additional_callbacks or []),
        ],
    )



def prepare_dataset(distribute_strategy, data, batch_size=16, val_image_count=0, use_mesh=False):

    AUTOTUNE = tf.data.experimental.AUTOTUNE

    ds = data
    # ds = ds.repeat()
    ds = ds.batch(batch_size, drop_remainder=use_mesh)

    if not use_mesh:
        options = tf.data.Options()
        options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.DATA
        ds = ds.with_options(options)

    ds = ds.prefetch(buffer_size=AUTOTUNE)

    return ds