import copy

import numpy as np

from iseg.nlp.gemma.gemma_presets import backbone_presets
from iseg.nlp.gemma.gemma_tokenizer import GemmaTokenizer


def _pack_x_y_sample_weight(x, y=None, sample_weight=None):
    if y is None:
        return x
    if sample_weight is None:
        return x, y
    return x, y, sample_weight


class GemmaPreprocessor:
    """Tokenize and pack strings on the host into NumPy model inputs."""

    def __init__(
        self,
        tokenizer,
        sequence_length=8192,
        add_start_token=True,
        add_end_token=True,
        **kwargs,
    ):
        del kwargs
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.add_start_token = add_start_token
        self.add_end_token = add_end_token
        self.built = True

    def build(self, input_shape=None):
        del input_shape
        self.built = True

    def _tokenize(self, x):
        if isinstance(x, np.ndarray) and x.ndim == 0:
            x = x.item()
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if isinstance(x, str):
            return self.tokenizer(x), False
        values = list(x)
        if any(isinstance(value, (list, tuple)) for value in values):
            raise ValueError(
                "GemmaPreprocessor accepts one text segment per example; "
                "combine multiple segments before preprocessing."
            )
        values = [value.decode("utf-8") if isinstance(value, bytes) else value for value in values]
        if not all(isinstance(value, str) for value in values):
            raise TypeError("GemmaPreprocessor inputs must be strings")
        return self.tokenizer(values), True

    def _pack_one(self, ids, sequence_length, add_start, add_end):
        ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        special_count = int(add_start) + int(add_end)
        content_length = max(sequence_length - special_count, 0)
        pieces = []
        if add_start:
            pieces.append(np.asarray([self.tokenizer.start_token_id], np.int32))
        pieces.append(ids[:content_length])
        if add_end and sequence_length > int(add_start):
            pieces.append(np.asarray([self.tokenizer.end_token_id], np.int32))
        token_ids = np.concatenate(pieces).astype(np.int32)[:sequence_length]
        padding_mask = np.arange(sequence_length) < len(token_ids)
        if len(token_ids) < sequence_length:
            token_ids = np.pad(
                token_ids,
                (0, sequence_length - len(token_ids)),
                constant_values=self.tokenizer.pad_token_id,
            )
        return token_ids, padding_mask

    def _pack(self, ids, batched, sequence_length, add_start, add_end):
        if batched:
            packed = [
                self._pack_one(value, sequence_length, add_start, add_end)
                for value in ids
            ]
            return (
                np.stack([value[0] for value in packed]),
                np.stack([value[1] for value in packed]),
            )
        return self._pack_one(ids, sequence_length, add_start, add_end)

    def call(self, x, y=None, sample_weight=None, sequence_length=None):
        ids, batched = self._tokenize(x)
        token_ids, padding_mask = self._pack(
            ids,
            batched,
            sequence_length or self.sequence_length,
            self.add_start_token,
            self.add_end_token,
        )
        x = {"token_ids": token_ids, "padding_mask": padding_mask}
        return _pack_x_y_sample_weight(x, y, sample_weight)

    def __call__(self, x, y=None, sample_weight=None, sequence_length=None):
        return self.call(x, y, sample_weight, sequence_length)

    def get_config(self):
        return {
            "sequence_length": self.sequence_length,
            "add_start_token": self.add_start_token,
            "add_end_token": self.add_end_token,
        }

    @classmethod
    def presets(cls):
        return copy.deepcopy(backbone_presets)

    @classmethod
    def tokenizer_cls(cls):
        return GemmaTokenizer

    @classmethod
    def from_preset(cls, preset, **kwargs):
        return cls(cls.tokenizer_cls().from_preset(preset), **kwargs)
