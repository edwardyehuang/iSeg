import keras

from iseg.utils.slash_utils import replace_slash


def _N(name):
    return replace_slash(name)


def print_keras_version():
    print(f"Keras version: {keras.__version__}")
