import keras
import ml_dtypes
import numpy as np


def h5py_dataset_to_numpy(value, dtype=None):
    if "dtype" in value.attrs and value.attrs["dtype"] == "bfloat16":
        value = np.asarray(value).astype(ml_dtypes.bfloat16, copy=False)
    else:
        value = np.array(value)
    if dtype is not None:
        value = value.astype(dtype, copy=False)
    return value


def h5py_dataset_converter(value, dtype=None, name=None, as_ref=False):
    del name, as_ref
    return keras.ops.convert_to_tensor(h5py_dataset_to_numpy(value), dtype=dtype)
