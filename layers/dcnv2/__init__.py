# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import os

from iseg.layers.dcnv2.dcnv2 import DCNv2_Base
from iseg.layers.dcnv2.dcnv2_flash import DCNv2_Flash


class DCNv2(DCNv2_Flash):
    def __init__(self, *args, implementation="auto", **kwargs):
        if implementation not in ("auto", "flash", "fallback"):
            raise ValueError(
                f"implementation must be 'auto', 'flash' or 'fallback', got {implementation!r}"
            )
        implementation = os.environ.get("DCNV2_IMPLEMENTATION", implementation)
        if implementation == "auto":
            implementation = "flash"
        super().__init__(*args, **kwargs)
        self.implementation = implementation

    def _forward(self, x, offset):
        if self.implementation == "fallback":
            return DCNv2_Base._forward(self, x, offset)
        return super()._forward(x, offset)

    def get_config(self):
        config = {"implementation": self.implementation}
        return {**super().get_config(), **config}
