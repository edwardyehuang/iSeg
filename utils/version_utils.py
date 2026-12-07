import keras
from packaging.version import Version


def is_keras3():
    return Version(keras.__version__).major == 3


def print_keras_version():
    print(f"Keras version: {keras.__version__}")
