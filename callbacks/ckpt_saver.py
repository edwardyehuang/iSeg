# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

from iseg.modelhelper import ModelHelper


class CheckpointSaver(keras.callbacks.OrbaxCheckpoint):
    def __init__(self, model_helper: ModelHelper):
        if model_helper.checkpoint_dir is None:
            raise ValueError("checkpoint_dir is required for CheckpointSaver")
        super().__init__(
            directory=model_helper.checkpoint_dir,
            save_freq="epoch",
            save_weights_only=False,
            save_on_background=True,
            max_to_keep=model_helper.max_to_keep,
        )
