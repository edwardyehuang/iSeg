# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


class VisualizationTensorRecord:
    def __init__(self, name, tensor, info=""):
        self.name = name
        self.tensor = keras.ops.stop_gradient(tensor)
        self.info = info


class VisualizationManager:
    def __init__(self):
        self.records = {}
        self._recording = False

    @property
    def recording(self):
        return self._recording

    @recording.setter
    def recording(self, value):
        self._recording = value

    def add_record(self, record):
        self.records[record.name] = record

    def easy_add(self, tensor, name="", info=""):
        if not name:
            name = getattr(tensor, "name", type(tensor).__name__)
        self.add_record(VisualizationTensorRecord(name, tensor, info))

    def clear(self):
        self.records.clear()


__vis_manager = VisualizationManager()


def get_visualization_manager():
    return __vis_manager
