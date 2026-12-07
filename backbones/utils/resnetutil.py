# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

from iseg.backbones.resnet_common import ResNet


class _InputHook(keras.Model):
    def __init__(self, target):
        super().__init__()
        self.target = target
        self.input_features = None

    def call(self, inputs, training=None):
        self.input_features = inputs
        return self.target(inputs, training=training)


def hook_aux_loss_layer(resnet_model):

    model: ResNet = resnet_model

    target_block = model.stacks[-1]
    target_block.blocks[0] = _InputHook(target_block.blocks[0])
    result = lambda: target_block.blocks[0].input_features

    return result
