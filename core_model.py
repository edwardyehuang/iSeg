# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras
import numpy as np

from iseg.core_inference import *
from iseg.utils.common import resize_image, get_scaled_size, get_tensor_shape

from iseg.metrics.utils import SegMetricBuilder
from iseg.losses.catecrossentropy_ignore_label import catecrossentropy_ignore_label_loss
from iseg.losses.ohem import get_ohem_fn
from iseg.utils.version_utils import is_keras3
from iseg.data_process.input_norm_types import InputNormTypes
from iseg.data_process.input_norm_keras import normalize_input_value_range


def is_float(tensor):
    return "float" in tensor.dtype.name


class SegModelInferenceConfig(object):

    def __init__(
        self,
        scale_rates=[1.0], 
        flip=False,
        use_cpu_cache=False,
        resize_method="bilinear",
        should_scale_result_back=True,
        should_flip_result_back=True,
    ):
        
        self.scale_rates = scale_rates
        self.flip = flip
        self.use_cpu_cache = use_cpu_cache
        self.resize_method = resize_method

        self.should_scale_result_back = should_scale_result_back
        self.should_flip_result_back = should_flip_result_back
    

    def to_dict(self):

        return {
            "scale_rates": self.scale_rates,
            "flip": self.flip,
            "use_cpu_cache": self.use_cpu_cache,
            "resize_method": self.resize_method,
            "should_scale_result_back": self.should_scale_result_back,
            "should_flip_result_back": self.should_flip_result_back,
        }



class SegBase(keras.Model):

    def __init__(
        self,
        num_class=21,
        input_norm_type=InputNormTypes.ZERO_MEAN,
        inference_configs: SegModelInferenceConfig = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_class = num_class
        self.inference_sliding_window_size = None
        self.input_norm_type = input_norm_type

        if inference_configs is None:
            inference_configs = SegModelInferenceConfig()
        self.inference_configs = inference_configs

    def call(self, inputs, training=None):
        normalized_inputs = self._normalize_inputs(inputs)
        return self.forward(normalized_inputs, training=training)

    def _normalize_inputs(self, inputs):
        if isinstance(inputs, dict):
            normalized = dict(inputs)
            image_key = getattr(self, "dict_inputs_image_key", "image")
            if image_key in normalized:
                normalized[image_key] = normalize_input_value_range(
                    normalized[image_key], self.input_norm_type
                )
            return normalized
        if isinstance(inputs, (tuple, list)):
            normalized = list(inputs)
            if normalized:
                normalized[0] = normalize_input_value_range(
                    normalized[0], self.input_norm_type
                )
            return type(inputs)(normalized)
        return normalize_input_value_range(inputs, self.input_norm_type)

    def forward(self, inputs, training=None):
        raise NotImplementedError(
            f"Subclasses of SegBase must implement forward(). "
            f"{self.__class__.__name__} does not implement it."
        )

    def inference(self, inputs, training=False, call_fn=None):
        return inference_fn(
            inputs,
            model=self,
            num_class=self.num_class,
            training=training,
            sliding_window_crop_size=self.inference_sliding_window_size,
            call_fn=call_fn,
        )
    

    def inference_with_scale_inputs_process(
        self, 
        inputs, 
        training=False, 
        scale_rate=1.0, 
        flip=False, 
        resize_method="bilinear"
    ):
        inputs = convert_to_list_if_dict(inputs)
        inputs = convert_to_list_if_single(inputs)
        first_input = inputs[0]

        if flip:
            inputs = multi_results_handler(
                inputs, lambda x: keras.ops.flip(x, axis=2)
            )

        sizes = get_scaled_size(first_input, scale_rate, pad_mode=1)
        inputs = multi_results_handler(
            inputs,
            lambda x: keras.ops.cast(x, "float32") if is_float(x) else x,
        )
        inputs = multi_results_handler(
            inputs,
            lambda x: resize_image(
                x,
                sizes,
                method=resize_method if is_float(x) else "nearest",
                name="inference_resize",
            ),
        )
        return inputs


    def get_scale_back_resize_method(self, output_index, default_method):
        """Resize method for scaling an output back to the input size.

        Called per model output by `inference_with_scale` when results are
        scaled back after scaled/flip inference. Override in subclasses whose
        outputs are categorical index maps (e.g. PanopticSegManaged returns
        "nearest" for its panoptic (class, instance-id) map, since bilinear
        would blend the ids).

        Args:
            output_index: Index of the output inside the model's output list.
            default_method: The harness's default resize method ("bilinear").

        Returns:
            The resize method string for this output.
        """

        return default_method

    def inference_with_scale(
        self,
        inputs,
        training=False,
        scale_rate=1.0,
        flip=False,
        resize_method="bilinear",
        should_scale_result_back=True,
        should_flip_result_back=True,
        call_fn=None,
    ):
        original_inputs_size = get_tensor_shape(
            get_first_tensor(inputs), return_list=True
        )[1:3]
        inputs = self.inference_with_scale_inputs_process(
            inputs,
            training=training,
            scale_rate=scale_rate,
            flip=flip,
            resize_method=resize_method,
        )
        sizes = get_tensor_shape(
            get_first_tensor(inputs), return_list=True
        )[1:3]
        inputs = free_from_list_if_single(inputs)

        sliding_window_size = self.inference_sliding_window_size
        if sliding_window_size is not None:
            sliding_window_size = (
                min(sliding_window_size[0], sizes[0]),
                min(sliding_window_size[1], sizes[1]),
            )

        logits = inference_fn(
            inputs,
            model=self,
            num_class=self.num_class,
            training=training,
            sliding_window_crop_size=sliding_window_size,
            call_fn=call_fn,
        )
        output_keys = list(logits.keys()) if isinstance(logits, dict) else None
        logits = convert_to_list_if_dict(logits)
        logits = convert_to_list_if_single(logits)

        if should_scale_result_back:
            logits = [
                resize_image(
                    x,
                    original_inputs_size,
                    method=self.get_scale_back_resize_method(i, resize_method),
                    name="inference_resize_back",
                )
                for i, x in enumerate(logits)
            ]

        if flip and should_flip_result_back:
            logits = multi_results_handler(
                logits, lambda x: keras.ops.flip(x, axis=2)
            )
        logits = free_from_list_if_single(logits)
        if output_keys is not None:
            if isinstance(logits, list):
                return dict(zip(output_keys, logits))
            return {output_keys[0]: logits}
        return logits

    def inference_with_multi_scales(
        self,
        inputs,
        training=False,
        scale_rates=[1.0],
        flip=False,
        use_cpu_cache=False,
        resize_method="bilinear",
        should_scale_result_back=True,
        should_flip_result_back=True,
        call_fn=None,
    ):
        if not scale_rates:
            raise ValueError("scale_rates must not be empty")

        flip_values = [False, True] if flip else [False]
        logits_sum_list = None
        output_keys = None
        for scale_rate in scale_rates:
            for inner_flip in flip_values:
                logits_list = self.inference_with_scale(
                    inputs,
                    training=training,
                    scale_rate=scale_rate,
                    flip=inner_flip,
                    resize_method=resize_method,
                    should_scale_result_back=should_scale_result_back,
                    should_flip_result_back=should_flip_result_back,
                    call_fn=call_fn,
                )
                if isinstance(logits_list, dict):
                    if output_keys is None:
                        output_keys = list(logits_list.keys())
                    logits_list = list(logits_list.values())
                logits_list = convert_to_list_if_single(logits_list)
                if use_cpu_cache:
                    logits_list = [np.asarray(x) for x in logits_list]
                if logits_sum_list is None:
                    logits_sum_list = logits_list
                else:
                    logits_sum_list = multi_results_add(
                        logits_sum_list, logits_list
                    )

        divide_factor = len(scale_rates) * len(flip_values)
        result = [x / divide_factor for x in logits_sum_list]
        if use_cpu_cache:
            result = [keras.ops.convert_to_tensor(x) for x in result]
        result = free_from_list_if_single(result)
        if output_keys is not None:
            if isinstance(result, list):
                return dict(zip(output_keys, result))
            return {output_keys[0]: result}
        return result

    def _stateless_inference(
        self, trainable_variables, non_trainable_variables, inputs
    ):
        latest_non_trainable = non_trainable_variables
        latest_losses = []

        def call_fn(x, training=False):
            nonlocal latest_non_trainable, latest_losses
            y_pred, latest_non_trainable, latest_losses = self.stateless_call(
                trainable_variables,
                latest_non_trainable,
                x,
                training=False,
                return_losses=True,
            )
            return y_pred

        inference_configs = self.inference_configs.to_dict()
        inference_configs["use_cpu_cache"] = False
        results = self.inference_with_multi_scales(
            inputs,
            training=False,
            call_fn=call_fn,
            **inference_configs,
        )
        return results, latest_non_trainable, latest_losses

    def compute_loss_and_updates(
        self,
        trainable_variables,
        non_trainable_variables,
        metrics_variables,
        x,
        y,
        sample_weight,
        training=False,
        optimizer_variables=None,
    ):
        if training or getattr(self, "evaluate_with_explicit_outputs", False):
            return super().compute_loss_and_updates(
                trainable_variables,
                non_trainable_variables,
                metrics_variables,
                x,
                y,
                sample_weight,
                training=training,
                optimizer_variables=optimizer_variables,
            )

        y_pred, non_trainable_variables, losses = self._stateless_inference(
            trainable_variables, non_trainable_variables, x
        )
        if losses:
            self._losses_override.clear()
            self._losses_override = losses
        if isinstance(y_pred, dict) and not isinstance(y, (dict, list, tuple)):
            y = {key: y for key in y_pred}
        elif isinstance(y_pred, (list, tuple)) and not isinstance(y, (list, tuple)):
            y = [y for _ in y_pred]
        loss, variables = self.stateless_compute_loss(
            trainable_variables,
            non_trainable_variables,
            metrics_variables,
            x=x,
            y=y,
            y_pred=y_pred,
            sample_weight=sample_weight,
            training=False,
        )
        if losses:
            self._losses_override.clear()
        _, non_trainable_variables, metrics_variables = variables
        return loss, (
            loss,
            y_pred,
            non_trainable_variables,
            metrics_variables,
        )

    def predict_step(self, state, data):
        trainable_variables, non_trainable_variables = state
        x, _, _ = keras.utils.unpack_x_y_sample_weight(data)
        outputs, non_trainable_variables, _ = self._stateless_inference(
            trainable_variables, non_trainable_variables, x
        )
        return outputs, non_trainable_variables

    def compute_metrics(self, x, y, y_pred, sample_weight=None):
        if isinstance(y_pred, dict) and not isinstance(y, (dict, list, tuple)):
            y = {key: y for key in y_pred}
        elif isinstance(y_pred, (list, tuple)) and not isinstance(y, (list, tuple)):
            y = [y for _ in y_pred]
        return super().compute_metrics(x, y, y_pred, sample_weight)


class SegFoundation(SegBase):
    def __init__(
        self,
        num_class=21,
        input_norm_type=InputNormTypes.ZERO_MEAN,
        custom_main_loss_fn=None,
        custom_main_metric_fn=None,
        num_aux_loss=0,
        aux_loss_rate=0.4,
        aux_metric_names=None,
        aux_metric_iou_masks=None,
        aux_metric_pre_fns=[],
        use_ohem=False,
        ohem_thresh=0.7,
        label_as_inputs=False,
        custom_aux_loss_fns=[],
        custom_aux_metrics_fns=[],
        use_focal_loss=False,
        focal_loss_gamma=2.0,
        focal_loss_alpha=1.0,
        class_weights=None,
        **kwargs,
    ):

        super().__init__(
            num_class=num_class,
            input_norm_type=input_norm_type,
            **kwargs
        )

        self.custom_main_loss_fn = custom_main_loss_fn
        self.custom_main_metric_fn = custom_main_metric_fn

        assert num_aux_loss >= 0, f"num_aux_loss must >= 0, found {num_aux_loss}"

        self.num_aux_loss = num_aux_loss
        self.discard_aux_outputs_during_inference = False

        if isinstance(aux_loss_rate, tuple):
            aux_loss_rate = list(aux_loss_rate)

        if not isinstance(aux_loss_rate, list):
            aux_loss_rate = [aux_loss_rate] * num_aux_loss

        assert (
            len(aux_loss_rate) == num_aux_loss
        ), f"aux_loss_rate must be scalar or has length = num_aux_loss, found {len(aux_loss_rate)}"

        if num_aux_loss == 0:
            aux_metric_names = None

        assert (aux_metric_names is None) or (
            len(aux_metric_names) == num_aux_loss
        ), f"aux_metric_names must be None or has equal length = num_aux_loss, found {len(aux_metric_names)}"


        self.aux_loss_rate = aux_loss_rate
        self.use_ohem = use_ohem
        self.ohem_thresh = ohem_thresh
        self.aux_metric_names = aux_metric_names
        self.aux_metric_iou_masks = aux_metric_iou_masks
        self.aux_metric_pre_fns = aux_metric_pre_fns
        self.label_as_inputs = label_as_inputs

        self.custom_aux_loss_fns = custom_aux_loss_fns
        self.custom_aux_metrics_fns = custom_aux_metrics_fns

        self.use_focal_loss = use_focal_loss
        self.focal_loss_gamma = focal_loss_gamma
        self.focal_loss_alpha = focal_loss_alpha

        self.model_class_weights = class_weights

    def inputs_process(self, image, label):
        is_label_collection = isinstance(label, (list, tuple, dict))

        if self.label_as_inputs:
            if is_label_collection:
                if isinstance(label, list):
                    label = tuple(label)
                if isinstance(label, tuple):
                    image = (image, *label)
                if isinstance(label, dict):
                    image_value = image
                    image = label.copy()
                    image["image"] = image_value
            else:
                image = (image, label)

        if self.num_aux_loss > 0:
            expected_num_outputs = self.num_aux_loss + 1
            if is_label_collection:
                assert len(label) == expected_num_outputs, (
                    f"Expected {expected_num_outputs} labels, found {len(label)}; "
                    "the number of labels must match the number of losses"
                )
                if isinstance(label, dict):
                    label = list(label.values())

                if isinstance(label, list):
                    label = tuple(label)
            else:
                label = tuple([label] * expected_num_outputs)

        return image, label
    

    def _index_to_output_key(self, index):
        key = index + 1
        key = f"output_{key}"

        return key


    def __aux_index_to_output_key(self, index):

        return self._index_to_output_key(index + 1)


    def add_class_weights (
        self,
        class_weights=None,
        new_class_weights=None,
    ):

        if new_class_weights is not None:
            new_class_weights = np.array(new_class_weights)

            if class_weights is not None:
                class_weights *= new_class_weights
            else:
                class_weights = new_class_weights

        return class_weights



    def custom_losses(
        self, 
        num_class, 
        ignore_label,
        batch_size,
        class_weights=None,
        reduction=False, 
        **kwargs):

        ohem_func = get_ohem_fn(thresh=self.ohem_thresh) if self.use_ohem else None

        class_weights = self.add_class_weights(
            new_class_weights=class_weights
        )
        class_weights = self.add_class_weights(
            class_weights=class_weights, 
            new_class_weights=self.model_class_weights
        )

        common_kwargs = {
            "num_class": num_class,
            "ignore_label": ignore_label,
            "batch_size": batch_size,
            "reduction": reduction,
            "class_weights":class_weights,
        }

        default_ce_loss = lambda post_func: catecrossentropy_ignore_label_loss(
            post_compute_fn=post_func, 
            use_focal_loss=self.use_focal_loss,
            focal_loss_gamma=self.focal_loss_gamma,
            focal_loss_alpha=self.focal_loss_alpha,
            **common_kwargs, 
            **kwargs,
        )

        if self.custom_main_loss_fn is not None:
            loss_dict = {self._index_to_output_key(0): self.custom_main_loss_fn(**common_kwargs, **kwargs)}
        else:
            loss_dict = {self._index_to_output_key(0): default_ce_loss(ohem_func)}

        if self.custom_aux_loss_fns is None or len(self.custom_aux_loss_fns) == 0:
            for i in range(self.num_aux_loss):
                loss_dict[self.__aux_index_to_output_key(i)] = default_ce_loss(None)
        else:
            assert (
                len(self.custom_aux_loss_fns) == self.num_aux_loss
            ), "custom_aux_loss_fns must be None or empty, or has same length with num_aux_loss"

            for i in range(self.num_aux_loss):
                if self.custom_aux_loss_fns[i] is not None:
                    loss = self.custom_aux_loss_fns[i](**common_kwargs, **kwargs)
                else:
                    loss = default_ce_loss(None)

                loss_dict[self.__aux_index_to_output_key(i)] = loss


        return loss_dict

    def custom_losses_weights(self):

        if is_keras3() and self.num_aux_loss == 0:
            return None

        weights_dict = {self._index_to_output_key(0): 1.0}

        for i in range(self.num_aux_loss):
            weights_dict[self.__aux_index_to_output_key(i)] = self.aux_loss_rate[i]

        return weights_dict

    def custom_metrics(self, num_class, ignore_label):

        metrics = SegMetricBuilder(num_class, ignore_label)

        # Handle main metrics

        custom_main_metric_fn = self.custom_main_metric_fn

        if custom_main_metric_fn is None:
            custom_main_metric_fn = []

        if isinstance(custom_main_metric_fn, tuple):
            custom_main_metric_fn = list(custom_main_metric_fn)
        
        if not isinstance(custom_main_metric_fn, list):
            custom_main_metric_fn = [custom_main_metric_fn]

        metrics.add(custom_metric_fns_list=custom_main_metric_fn)

        # Rest of the code is for aux metrics

        # IOU masks for aux metrics
        aux_metric_iou_masks = self.aux_metric_iou_masks

        if aux_metric_iou_masks is None or len(aux_metric_iou_masks) == 0:
            aux_metric_iou_masks = [False] * self.num_aux_loss

        assert len(aux_metric_iou_masks) == self.num_aux_loss

        # Pre_compute_fns for aux metrics
        aux_metric_pre_fns = self.aux_metric_pre_fns

        if aux_metric_pre_fns is None or len(aux_metric_pre_fns) == 0:
            aux_metric_pre_fns = [None] * self.num_aux_loss

        assert len(aux_metric_pre_fns) == self.num_aux_loss

        # custom metric fns for aux metrics
        custom_aux_metrics_fns = self.custom_aux_metrics_fns

        if custom_aux_metrics_fns is None or len(custom_aux_metrics_fns) == 0:
            custom_aux_metrics_fns = [[]] * self.num_aux_loss
        
        assert len(custom_aux_metrics_fns) == self.num_aux_loss


        # Build aux metrics

        for i in range(self.num_aux_loss):

            prefix = "aux" if self.aux_metric_names is None else self.aux_metric_names[i]
            metrics.add(
                f"{prefix}_{i}", 
                use_iou=aux_metric_iou_masks[i],
                pre_compute_fn=aux_metric_pre_fns[i],
                custom_metric_fns_list=custom_aux_metrics_fns[i],
            )

        return metrics.to_dict(self._index_to_output_key)

    def multi_optimizers_layers(self):

        return None
