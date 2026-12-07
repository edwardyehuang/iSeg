# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

from datetime import datetime

import keras


class TimeCallback(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"System time : {datetime.now()}\n")
