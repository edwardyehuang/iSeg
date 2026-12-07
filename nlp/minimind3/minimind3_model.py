import keras
import numpy as np

from iseg.nlp.minimind3.minimind3_config import MiniMind3Config
from iseg.nlp.minimind3.minimind3_layers import (
    MiniMind3DecoderBlock,
    MiniMind3RMSNorm,
)


class MiniMind3Model(keras.Model):
    """MiniMind-3 decoder-only language model with a tied LM head."""

    def __init__(self, config: MiniMind3Config = None, **kwargs):
        super().__init__(**kwargs)
        self.config = config or MiniMind3Config()
        self.embed_tokens = keras.layers.Embedding(
            self.config.vocab_size,
            self.config.hidden_size,
            name="embed_tokens",
        )
        self.blocks = [
            MiniMind3DecoderBlock(self.config, name=f"layer_{i}")
            for i in range(self.config.num_hidden_layers)
        ]
        self.norm = MiniMind3RMSNorm(
            epsilon=self.config.rms_norm_eps, name="norm"
        )

    def call(self, input_ids, caches=None, start_pos=0):
        """Return logits and updated per-layer `(key, value)` caches."""
        x = self.embed_tokens(input_ids)
        new_caches = []
        for i, block in enumerate(self.blocks):
            cache = caches[i] if caches is not None else None
            x, new_cache = block(x, cache=cache, start_pos=start_pos)
            new_caches.append(new_cache)
        x = self.norm(x)
        logits = keras.ops.matmul(
            x, keras.ops.transpose(self.embed_tokens.embeddings)
        )
        return logits, new_caches

    def build_model(self):
        """Eagerly create all variables with a one-token forward pass."""
        self(np.zeros((1, 1), dtype=np.int32))
        return self
