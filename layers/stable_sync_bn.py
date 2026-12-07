import keras


SyncBatchNormalization = keras.layers.BatchNormalization
StableSyncBatchNormalization = keras.layers.BatchNormalization

__all__ = ["SyncBatchNormalization", "StableSyncBatchNormalization"]
