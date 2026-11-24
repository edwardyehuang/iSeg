import keras
import tensorflow as tf


class StableSyncBatchNormalization(keras.layers.BatchNormalization):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("synchronized", True)
        super().__init__(*args, **kwargs)

    def _sync_calculate_mean_and_var(
        self, x, reduction_axes, keep_dims, mask=None
    ):
        y = tf.cast(x, tf.float32) if x.dtype == tf.float16 else x
        replica_ctx = tf.distribute.get_replica_context()
        if not replica_ctx:
            return self._no_sync_calculate_mean_and_var(
                x, reduction_axes, keep_dims, mask=mask
            )

        if mask is not None:
            mask_weights = tf.cast(mask, y.dtype)
            mask_weights = tf.expand_dims(mask_weights, axis=-1)
            y = y * mask_weights
            local_count = tf.broadcast_to(mask_weights, tf.shape(y))
        else:
            mask_weights = None
            local_count = tf.ones_like(y)

        local_sum = tf.reduce_sum(y, axis=reduction_axes, keepdims=True)
        local_count = tf.reduce_sum(local_count, axis=reduction_axes, keepdims=True)
        count_sum = replica_ctx.all_reduce(tf.distribute.ReduceOp.SUM, local_count)
        y_sum = replica_ctx.all_reduce(tf.distribute.ReduceOp.SUM, local_sum)
        mean = y_sum / count_sum

        centered = y - tf.stop_gradient(mean)
        if mask_weights is not None:
            centered = centered * mask_weights
        local_squared_sum = tf.reduce_sum(
            tf.square(centered), axis=reduction_axes, keepdims=True
        )
        squared_sum = replica_ctx.all_reduce(
            tf.distribute.ReduceOp.SUM, local_squared_sum
        )
        variance = squared_sum / count_sum

        if not keep_dims:
            mean = tf.squeeze(mean, reduction_axes)
            variance = tf.squeeze(variance, reduction_axes)
        if x.dtype == tf.float16:
            return tf.cast(mean, tf.float16), tf.cast(variance, tf.float16)
        return mean, variance
