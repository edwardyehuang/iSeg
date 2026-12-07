import warnings

import numpy as np

from iseg.nlp.gemma.gemma_preprocessor import GemmaPreprocessor


class GemmaCausalLMPreprocessor(GemmaPreprocessor):
    """Host preprocessing for next-token training and text generation."""

    def call(self, x, y=None, sample_weight=None, sequence_length=None):
        if y is not None or sample_weight is not None:
            warnings.warn(
                "GemmaCausalLMPreprocessor generates labels and sample weights; "
                "the supplied values are ignored.",
                UserWarning,
                stacklevel=2,
            )
        ids, batched = self._tokenize(x)
        token_ids, padding_mask = self._pack(
            ids,
            batched,
            (sequence_length or self.sequence_length) + 1,
            self.add_start_token,
            self.add_end_token,
        )
        features = {
            "token_ids": token_ids[..., :-1],
            "padding_mask": padding_mask[..., :-1],
        }
        return features, token_ids[..., 1:], padding_mask[..., 1:]

    def generate_preprocess(self, x, sequence_length=None):
        ids, batched = self._tokenize(x)
        token_ids, padding_mask = self._pack(
            ids,
            batched,
            sequence_length or self.sequence_length,
            self.add_start_token,
            False,
        )
        return {"token_ids": token_ids, "padding_mask": padding_mask}

    def generate_postprocess(self, x):
        token_ids = np.asarray(x["token_ids"])
        padding_mask = np.asarray(x["padding_mask"], dtype=bool)
        unbatched = token_ids.ndim == 1
        if unbatched:
            token_ids = token_ids[None, :]
            padding_mask = padding_mask[None, :]
        outputs = []
        for ids, mask in zip(token_ids, padding_mask):
            keep = mask.copy()
            for special_id in (
                self.tokenizer.start_token_id,
                self.tokenizer.pad_token_id,
                self.tokenizer.end_token_id,
            ):
                keep &= ids != special_id
            outputs.append(self.tokenizer.detokenize(ids[keep]))
        return outputs[0] if unbatched else outputs
