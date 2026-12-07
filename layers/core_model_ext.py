# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

import iseg.static_strings as ss

from iseg.core_model import SegFoundation
from iseg.backbones.feature_extractor import get_backbone
from iseg.utils.common import resize_image
from iseg.utils.keras_ops import capture_func
from iseg.utils.version_utils import is_keras3
from iseg.utils.keras3_utils import _N
from iseg.utils.value_utils import values_to_list, add_list_to_flattened_dict
from iseg.utils.tensor_utils import get_tensor_shape

from iseg.data_process.input_norm_types import InputNormTypes

import iseg.utils.common


class SegManaged(SegFoundation):
    def __init__(
        self,
        backbone_name=ss.RESNET50,
        backbone_weights_path=None,
        backbone_custom_fn=None,
        backbone_force_eval_mode=False,
        backbone_outputs_dict_key="endpoints",
        backbone_outputs_dict_flatten_endpoints=False,
        backbone_drop_path_rate=-1.0, # negative value means use default drop path rate for each backbone
        output_stride=32,
        num_class=21,
        input_norm_type=InputNormTypes.ZERO_MEAN,
        build_input_size=(512, 512),
        custom_main_loss_fn=None,
        num_aux_loss=0,
        aux_loss_rate=0.4,
        aux_metric_names=None,
        custom_aux_loss_fns=[],
        use_ohem=False,
        ohem_thresh=0.7,
        use_focal_loss=False,
        focal_loss_gamma=2.0,
        focal_loss_alpha=1.0,
        class_weights=None,
        label_as_inputs=False,
        label_as_backbone_inputs=False,
        label_as_head_inputs=False,
        image_as_head_inputs=False,
        use_custom_logits=False,
        logits_conv_postfix=None,
        logits_upsample_masks=None,
        resnet_multi_grids=[1, 2, 4],
        efficientnet_use_top=True,
        dict_inputs_image_key="image",
        dict_inputs_label_key="label",
        head_inputs_always_dict=False,
        head_results_direct_output=False,
        use_dict_outputs=False,
        **kwargs,
    ):

        super().__init__(
            num_class=num_class,
            input_norm_type=input_norm_type,
            custom_main_loss_fn=custom_main_loss_fn,
            num_aux_loss=num_aux_loss,
            aux_loss_rate=aux_loss_rate,
            aux_metric_names=aux_metric_names,
            use_ohem=use_ohem,
            ohem_thresh=ohem_thresh,
            use_focal_loss=use_focal_loss,
            focal_loss_gamma=focal_loss_gamma,
            focal_loss_alpha=focal_loss_alpha,
            class_weights=class_weights,
            label_as_inputs=label_as_inputs,
            custom_aux_loss_fns=custom_aux_loss_fns,
            **kwargs,
        )

        self.backbone_name = backbone_name
        self.backbone_weights_path = backbone_weights_path
        self.backbone_force_eval_mode = backbone_force_eval_mode
        self.output_stride = output_stride

        self.label_as_backbone_inputs = label_as_backbone_inputs
        self.label_as_head_inputs = label_as_head_inputs

        self.image_as_head_inputs = image_as_head_inputs

        self.use_custom_logits = use_custom_logits
        self.logits_upsample_masks = logits_upsample_masks

        self.head = None

        label_shape = None

        align_corners = iseg.utils.common.DEFAULT_ALIGN_CORNERS

        build_input_size = list(build_input_size)
        build_input_height = build_input_size[0]
        build_input_width = build_input_size[1]

        if align_corners:
            build_input_height += 1
            build_input_width += 1

        if self.label_as_inputs and self.label_as_backbone_inputs:
            label_shape = (1, build_input_height, build_input_width)

        image_shape = (1, build_input_height, build_input_width, 3)

        self.backbone = get_backbone(
            self.backbone_name,
            custom_backbone_fn=backbone_custom_fn,
            output_stride=self.output_stride,
            weights_path=self.backbone_weights_path,
            return_endpoints=True,
            image_shape=image_shape,
            label_shape=label_shape,
            resnet_multi_grids=resnet_multi_grids,
            efficientnet_use_top=efficientnet_use_top,
            drop_path_rate=backbone_drop_path_rate,
        )

        if not self.use_custom_logits:
            logits_conv_name = "logits_conv"
            if logits_conv_postfix is not None:
                logits_conv_name = f"{logits_conv_name}_{logits_conv_postfix}"
            self.logits_conv = keras.layers.Conv2D(
                self.num_class,
                (1, 1),
                name=_N(f"{self.name}/{logits_conv_name}"),
            )
            self.aux_logits_convs = self.build_aux_logits_conv(
                self.num_aux_loss, self.aux_metric_names
            )

        self.layers_for_multi_optimizers = None
        self.dict_inputs_image_key = dict_inputs_image_key
        self.dict_inputs_label_key = dict_inputs_label_key
        self.backbone_outputs_dict_key = backbone_outputs_dict_key
        self.backbone_outputs_dict_flatten_endpoints = (
            backbone_outputs_dict_flatten_endpoints
        )
        self.head_results_direct_output = head_results_direct_output
        self.head_inputs_always_dict = head_inputs_always_dict
        self.use_dict_outputs = use_dict_outputs

    def build_aux_logits_conv(self, num_aux_loss, aux_metric_names=None):
        aux_logits_convs = []
        for i in range(num_aux_loss):
            prefix = "aux" if aux_metric_names is None else aux_metric_names[i]
            aux_logits_convs.append(
                keras.layers.Conv2D(
                    self.num_class,
                    (1, 1),
                    name=_N(f"{self.name}/{prefix}_logits_conv_{i}"),
                )
            )
        return aux_logits_convs

    def compute_backbone_results(self, backbone_inputs, training=None):
        if self.backbone_force_eval_mode:
            training = False
        return self.backbone(backbone_inputs, training=training)

    def compute_head_results(self, head_inputs, training=None):
        if not isinstance(head_inputs, dict):
            if not isinstance(head_inputs, list):
                head_inputs = list(head_inputs) if isinstance(head_inputs, tuple) else [head_inputs]
            head_inputs = [
                keras.ops.zeros((), dtype="float32") if x is None else x
                for x in head_inputs
            ]

        head_results = self.head(head_inputs, training=training)
        if isinstance(head_results, tuple):
            head_results = list(head_results)
        if not isinstance(head_results, list):
            head_results = [head_results]
        return head_results

    def compute_logits_results(self, logits_inputs):
        if self.use_custom_logits:
            return logits_inputs

        logits_list = [self.logits_conv(logits_inputs[0])]
        for i, conv in enumerate(self.aux_logits_convs):
            logits_list.append(conv(logits_inputs[i + 1]))
        return logits_list

    def compute_logits_upsample(self, logits_list, inputs_size):
        if self.logits_upsample_masks is None:
            return [
                self.upsample_single_logits(logits, inputs_size)
                for logits in logits_list
            ]

        assert len(self.logits_upsample_masks) == len(logits_list)
        results = []
        for logits, should_upsample in zip(logits_list, self.logits_upsample_masks):
            if should_upsample:
                logits = self.upsample_single_logits(logits, inputs_size)
            results.append(logits)
        return results

    def upsample_single_logits(self, logits, target_size):
        dtype_name = getattr(logits.dtype, "name", str(logits.dtype))
        method = "nearest" if dtype_name == "int32" else "bilinear"
        return resize_image(logits, target_size, method=method)

    def compute_final_results(self, logits_list):
        results_dict = {}
        for i, logits in enumerate(logits_list):
            if isinstance(logits, list):
                logits = [keras.ops.cast(x, "float32") for x in logits]
            else:
                logits = keras.ops.cast(logits, "float32")
            results_dict[self._index_to_output_key(i)] = logits
        return results_dict
    


    def forward(self, inputs, training=None):

        return self._call_internal(inputs, training=training)
    

    def _call_internal(self, inputs, training=None):
        x = inputs
        label = None
        is_dict_inputs = isinstance(x, dict)

        if self.label_as_inputs:
            if not is_dict_inputs:
                x, label = x
            else:
                inputs_dict = x.copy()
                x = inputs_dict.pop(self.dict_inputs_image_key)
                label = inputs_dict

        image_tensor = x
        inputs_size = get_tensor_shape(image_tensor, return_list=True)[1:3]

        if is_dict_inputs:
            image_tensor = {self.dict_inputs_image_key: image_tensor}

        backbone_inputs = self.build_sub_model_inputs(
            image_tensor, 
            label, 
            cond=self.label_as_inputs and self.label_as_backbone_inputs
        )

        backbone_inputs = self.extract_if_single_element(backbone_inputs)
        endpoints = self.compute_backbone_results(backbone_inputs, training=training)


        if self.head_inputs_always_dict:
            is_dict_inputs = True

            if label is not None and not isinstance(label, dict):
                label = {self.dict_inputs_label_key: label}

        if is_dict_inputs and not isinstance(image_tensor, dict):
            image_tensor = {self.dict_inputs_image_key: image_tensor}

        if is_dict_inputs:
            if self.backbone_outputs_dict_flatten_endpoints:
                head_inputs = add_list_to_flattened_dict(
                    self.backbone_outputs_dict_key, 
                    endpoints, 
                )
            else:
                head_inputs = {self.backbone_outputs_dict_key: endpoints}
        else:
            head_inputs = [endpoints] # for backward compatibility

        # Compute head results

        head_inputs = self.build_sub_model_inputs(
            head_inputs, 
            label, 
            cond=self.label_as_inputs and self.label_as_head_inputs
        )

        if self.image_as_head_inputs:
            # head_inputs += [image_tensor]
            head_inputs = self.build_sub_model_inputs(
                head_inputs, 
                image_tensor, 
                cond=True
            )

        head_inputs = self.extract_if_single_element(head_inputs)
        head_results = self.compute_head_results(head_inputs, training=training)

        if self.head_results_direct_output:
            return head_results

        # Handle logits

        logits_list = self.compute_logits_results(head_results)
        logits_list = self.compute_logits_upsample(logits_list, inputs_size=inputs_size)

        logits_list = self.compute_final_results(logits_list)

        if self.use_dict_outputs and not isinstance(logits_list, dict):
            logits_list = self.map_results_to_dict(logits_list)

        return logits_list


    def map_results_to_dict(self, results_list):

        results_dict = dict()

        for i in range(len(results_list)):
            output_key = self._index_to_output_key(i)
            results_dict[output_key] = results_list[i]

        return results_dict
    

    def build_sub_model_inputs(
        self, 
        inputs, 
        value_to_add=None,
        cond=False
    ):
        
        if not cond:
            return inputs

        is_dict_inputs = isinstance(inputs, dict)
        is_dict_value_to_add = isinstance(value_to_add, dict)

        assert is_dict_inputs == is_dict_value_to_add, "Inputs and value_to_add must be both dict or not dict"

        if not is_dict_inputs:
            inputs = values_to_list(inputs)
            value_to_add = values_to_list(value_to_add)

            return inputs + value_to_add
        
        inputs_dict = inputs.copy()
        inputs_dict.update(value_to_add)

        return inputs_dict
    

    def extract_if_single_element(self, possible_collection):

        if isinstance(possible_collection, (list, tuple, dict)) and len(possible_collection) == 1:
            if isinstance(possible_collection, dict):
                return list(possible_collection.values())[0]
            
            return possible_collection[0]
        
        return possible_collection
        
    
    def multi_optimizers_layers(self):
        
        return self.layers_for_multi_optimizers

        #return super().multi_optimizers_layers()


    def on_epoch_end(self, epoch, logs={}):

        head_on_epoch_end_func = capture_func(self.head, "on_epoch_end")

        if head_on_epoch_end_func is not None:
            head_on_epoch_end_func(epoch, logs)

        backbone_on_epoch_end_func = capture_func(self.backbone, "on_epoch_end")

        if backbone_on_epoch_end_func is not None:
            backbone_on_epoch_end_func(epoch, logs)