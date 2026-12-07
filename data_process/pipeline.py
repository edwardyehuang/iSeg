# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import tensorflow as tf
from iseg.data_process.augments import *


class AugmentationsPipeLine(object):
    def __init__(
        self, 
        target_height=None, 
        target_width=None, 
        augments=None,
        perform_post_process=True,
        name=None
    ):
        super().__init__()

        if name is None:
            name = type(self).__name__

        self.name = name
        self.augments = [] if augments is None else list(augments)
        self.target_height = target_height if target_height is not None and target_height > 0 else None
        self.target_width = target_width if target_width is not None and target_width > 0 else None

        self._printed_processed_augments = False

        self.perform_post_process = perform_post_process

    def post_process(self, image, label):

        image = tf.cast(image, tf.float32)

        has_target_size = self.target_height is not None and self.target_width is not None

        if has_target_size:
            image.set_shape([self.target_height, self.target_width, image.shape[-1]])

        if label is not None:
            label = tf.cast(label, tf.int32)

            if has_target_size:
                label.set_shape([self.target_height, self.target_width, label.shape[-1]])

            label = tf.squeeze(label)

        return image, label

    @tf.autograph.experimental.do_not_convert
    def process(self, *inputs):

        processed_arugments = []

        for augment in self.augments:

            inputs = augment(*inputs)

            processed_arugments.append(augment.name)

        if not self._printed_processed_augments:
            print(f"Processed augments = {processed_arugments}")
            self._printed_processed_augments = True

        if self.perform_post_process:
            return self.post_process(*inputs)

        return inputs
    

    def __call__(self, ds):

        if ds is None:
            return ds

        return ds.map(self.process, num_parallel_calls=tf.data.experimental.AUTOTUNE)


class ClassificationAugmentationsPipeLine(AugmentationsPipeLine):
    def __init__(self, target_height=None, target_width=None, augments=None, name=None):
        super().__init__(
            target_height=target_height,
            target_width=target_width,
            augments=augments if augments is not None else [],
            perform_post_process=False,
            name=name,
        )

    def post_process(self, image, label):
        image = tf.cast(image, tf.float32)

        has_target_size = self.target_height is not None and self.target_width is not None

        if has_target_size:
            image.set_shape([self.target_height, self.target_width, image.shape[-1]])

        if label is not None:
            label = tf.cast(label, tf.int32)
            label = tf.reshape(label, [])

        return image, label

    @tf.autograph.experimental.do_not_convert
    def process(self, image, label):
        processed_arugments = []

        for augment in self.augments:
            outputs = augment(image, label)

            if isinstance(outputs, tuple) or isinstance(outputs, list):
                image, label = outputs
            else:
                image = outputs

            processed_arugments.append(augment.name)

        if not self._printed_processed_augments:
            print(f"Processed augments = {processed_arugments}")
            self._printed_processed_augments = True

        return self.post_process(image, label)


class StandardAugmentationsPipeline(AugmentationsPipeLine):
    def __init__(
        self,
        training=False,
        mean_pixel=[127.5, 127.5, 127.5],
        ignore_label=255,
        max_resize_height=None,
        max_resize_width=None,
        crop_height=513,
        crop_width=513,
        eval_crop_height=None,
        eval_crop_width=None,
        prob_of_flip=0.5,
        prob_of_erase=0.5,
        min_scale_factor=0.5,
        max_scale_factor=2.0,
        scale_factor_step_size=0.1,
        random_brightness=False,
        photo_metric_distortions=False,
        seg_rand_augment=False,
        seg_rand_augment_num_layers=2,
        seg_rand_augment_magnitude=9.0,
        random_erase=True,
        random_jepg_quality=False,
        random_noisy_eval_level=0,
        name=None,
    ):

        if eval_crop_height is None:
            eval_crop_height = crop_height

        if eval_crop_width is None:
            eval_crop_width = crop_width

        if not training:
            crop_height = eval_crop_height
            crop_width = eval_crop_width

        super().__init__(target_height=crop_height, target_width=crop_width, name=name)

        self.ignore_label = ignore_label

        augments = []

        if max_resize_height or max_resize_width:
            augments.append(ResizeAugment(max_resize_height, max_resize_width))

        if training:
            augments.append(RandomScaleAugment(
                min_scale_factor, 
                max_scale_factor, 
                scale_factor_step_size,
                break_aspect_ratio=False,
            ))

        if training:
            if random_brightness:
                augments.append(RandomBrightnessAugment(execute_prob=0.5))

            if photo_metric_distortions:
                augments.append(RandomPhotoMetricDistortions())

            # Label-aware RandAugment sits with the photometric augments:
            # after the scale jitter, before pad/crop (same relative position
            # as autoaugment in the official deeplab2 kMaX recipe).
            if seg_rand_augment:
                if random_brightness or photo_metric_distortions:
                    # RandAugment's photometric ops (brightness/contrast/color)
                    # duplicate RandomBrightnessAugment /
                    # RandomPhotoMetricDistortions: two stacked photometric
                    # sources over-distort the color distribution. Turn one
                    # side off via cfg (random_brightness=False /
                    # photo_metric_distortion=False).
                    print(
                        "WARNING: seg_rand_augment is ON together with "
                        "random_brightness/photo_metric_distortions — their "
                        "photometric ops overlap (two photometric sources "
                        "stacked). Consider disabling one side in the cfg."
                    )
                augments.append(RandAugmentSegAugment(
                    num_layers=seg_rand_augment_num_layers,
                    magnitude=seg_rand_augment_magnitude,
                    ignore_label=ignore_label,
                ))

        pad_value = tf.reshape(mean_pixel, [1, 1, 3])

        augments.append(PadAugment(crop_height, crop_width, pad_value, ignore_label))

        if training:
            augments.append(RandomCropAugment(crop_height, crop_width))
            augments.append(RandomFlipAugment(prob_of_flip))

            if random_erase:

                print("Using random erase augment")

                augments.append(RandomErasingAugment(
                    prob=prob_of_erase,
                    min_area_size=0,
                    max_area_size=0.25,
                    min_area_count=1,
                    max_area_count=5,
                    use_fill_noise_color=True,
                    ignore_label=ignore_label,
                ))

            if random_jepg_quality:
                augments.append(RandomJEPGQualityAugment())
        else:
            if random_noisy_eval_level > 0 + 1e-3:
                augments.append(RandomNoisyEvalAugment(noise_level=random_noisy_eval_level))

        self.augments = augments

    def post_process(self, image, label):

        image, label = super().post_process(image, label)

        # Panoptic two-channel labels ([H, W, 2]): pad/erase/geometric
        # augments fill BOTH channels with ignore_label, but the contract is
        # that the instance channel is meaningful only where the class
        # channel is not ignore. Restore it here (after every augment) so
        # downstream consumers (SSS seed losses, kMaX gt targets, PQ metric)
        # can rely on "void <=> instance id 0".
        if label is not None and label.shape.rank == 3 and label.shape[-1] == 2:
            is_void = tf.equal(label[..., 0], self.ignore_label)  # [H, W]
            instance = tf.where(is_void, tf.zeros_like(label[..., 1]), label[..., 1])  # [H, W]
            label = tf.stack([label[..., 0], instance], axis=-1)  # [H, W, 2]

        return image, label
