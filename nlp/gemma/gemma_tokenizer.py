import base64
import copy
import json
import os

import numpy as np

from iseg.nlp.gemma.gemma_presets import backbone_presets


class GemmaTokenizer:
    """Host-side SentencePiece tokenizer with Gemma special-token checks."""

    def __init__(self, proto=None, **kwargs):
        del kwargs
        self.start_token = "<bos>"
        self.end_token = "<eos>"
        self.pad_token = "<pad>"
        self._processor = None
        self.set_proto(proto)

    def set_proto(self, proto):
        if proto is None:
            self._processor = None
            self.start_token_id = self.end_token_id = self.pad_token_id = None
            return
        try:
            import sentencepiece
        except ImportError as error:
            raise ImportError(
                "GemmaTokenizer requires the optional `sentencepiece` package "
                "on the host; model computation does not require it."
            ) from error
        processor = sentencepiece.SentencePieceProcessor()
        if isinstance(proto, (str, os.PathLike)):
            processor.load(os.fspath(proto))
        else:
            processor.load_from_serialized_proto(bytes(proto))
        self._processor = processor
        vocabulary = self.get_vocabulary()
        for token in (self.start_token, self.end_token, self.pad_token):
            if token not in vocabulary:
                raise ValueError(f"Cannot find required token `{token}` in vocabulary")
        self.start_token_id = self.token_to_id(self.start_token)
        self.end_token_id = self.token_to_id(self.end_token)
        self.pad_token_id = self.token_to_id(self.pad_token)

    def _require_processor(self):
        if self._processor is None:
            raise ValueError("A SentencePiece proto must be loaded before tokenization")
        return self._processor

    def vocabulary_size(self):
        return len(self._require_processor())

    def get_vocabulary(self):
        processor = self._require_processor()
        return [processor.id_to_piece(i) for i in range(len(processor))]

    def token_to_id(self, token):
        return int(self._require_processor().piece_to_id(token))

    def id_to_token(self, token_id):
        return self._require_processor().id_to_piece(int(token_id))

    def tokenize(self, inputs):
        processor = self._require_processor()
        if isinstance(inputs, str):
            return np.asarray(processor.encode(inputs), dtype=np.int32)
        if isinstance(inputs, np.ndarray) and inputs.ndim == 0:
            return self.tokenize(str(inputs.item()))
        return [self.tokenize(value) for value in inputs]

    def __call__(self, inputs):
        return self.tokenize(inputs)

    def detokenize(self, token_ids):
        processor = self._require_processor()
        if isinstance(token_ids, np.ndarray) and token_ids.ndim <= 1:
            return processor.decode(np.asarray(token_ids).astype(int).tolist())
        if isinstance(token_ids, (list, tuple)) and (
            not token_ids or isinstance(token_ids[0], (int, np.integer))
        ):
            return processor.decode([int(value) for value in token_ids])
        return [self.detokenize(value) for value in token_ids]

    def encode(self, text):
        return self.tokenize(text)

    def decode(self, token_ids):
        return self.detokenize(token_ids)

    @classmethod
    def presets(cls):
        return copy.deepcopy(backbone_presets)

    @classmethod
    def from_preset(cls, preset, **kwargs):
        if not os.path.isdir(preset):
            raise ValueError(
                "GemmaTokenizer.from_preset expects a downloaded preset directory; "
                "remote Kaggle handles are not resolved without KerasNLP."
            )
        model_path = os.path.join(preset, "tokenizer.model")
        if os.path.isfile(model_path):
            return cls(model_path, **kwargs)
        config_path = os.path.join(preset, "tokenizer.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"No tokenizer.model or tokenizer.json found in {preset}"
            )
        with open(config_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        config = payload.get("config", payload)
        proto = config.get("proto")
        if proto is None:
            raise ValueError(f"No serialized SentencePiece proto in {config_path}")
        if isinstance(proto, str):
            proto = base64.b64decode(proto)
        return cls(proto, **kwargs)
