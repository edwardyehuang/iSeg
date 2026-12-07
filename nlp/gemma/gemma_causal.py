# Copyright 2024 The KerasNLP Authors
# Licensed under the Apache License, Version 2.0.

import copy
import math

import jax
import jax.numpy as jnp
import keras
import numpy as np

from iseg.nlp.gemma.gemma_backbone import GemmaBackbone
from iseg.nlp.gemma.gemma_causal_lm_preprocessor import GemmaCausalLMPreprocessor
from iseg.nlp.gemma.gemma_presets import backbone_presets
from iseg.nlp.gemma.gemma_tokenizer import GemmaTokenizer


class GemmaCausalLM(keras.Model):
    """Gemma causal language model with JAX autoregressive generation."""

    def __init__(self, backbone, preprocessor=None, **kwargs):
        self.backbone = backbone
        self.preprocessor = preprocessor
        inputs = backbone.input
        hidden_states = backbone(inputs)
        outputs = backbone.token_embedding(hidden_states, reverse=True)
        super().__init__(inputs=inputs, outputs=outputs, **kwargs)
        self.sampler = "greedy"
        self.compile(
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            optimizer=keras.optimizers.Adam(2e-5),
            metrics=[keras.metrics.SparseCategoricalAccuracy()],
            sampler="greedy",
            jit_compile=True,
        )

    def compile(self, *args, sampler="greedy", **kwargs):
        self.sampler = sampler
        super().compile(*args, **kwargs)

    @classmethod
    def presets(cls):
        return copy.deepcopy(backbone_presets)

    @classmethod
    def backbone_cls(cls):
        return GemmaBackbone

    @classmethod
    def preprocessor_cls(cls):
        return GemmaCausalLMPreprocessor

    def call_with_cache(self, token_ids, cache, cache_update_index):
        """Return `(logits, hidden_states, cache)` for cached decoding."""
        x = self.backbone.token_embedding(token_ids)
        x = x * math.sqrt(self.backbone.hidden_dim)
        caches = []
        for i, transformer_layer in enumerate(self.backbone.transformer_layers):
            x, next_cache = transformer_layer(
                x,
                cache=cache[:, i, ...],
                cache_update_index=cache_update_index,
            )
            caches.append(next_cache)
        cache = keras.ops.stack(caches, axis=1)
        hidden_states = self.backbone.layer_norm(x)
        logits = self.backbone.token_embedding(hidden_states, reverse=True)
        return logits, hidden_states, cache

    def _build_cache(self, token_ids):
        batch_size = keras.ops.shape(token_ids)[0]
        max_length = keras.ops.shape(token_ids)[1]
        shape = (
            batch_size,
            self.backbone.num_layers,
            2,
            max_length,
            self.backbone.num_key_value_heads,
            self.backbone.head_dim,
        )
        cache = keras.ops.zeros(shape, dtype=self.compute_dtype)
        _, hidden_states, cache = self.call_with_cache(token_ids, cache, 0)
        return hidden_states, cache

    def _cached_function(self):
        function = getattr(self, "_gemma_jitted_cached_call", None)
        if function is None:
            function = jax.jit(
                lambda token_ids, cache, index: self.call_with_cache(
                    token_ids, cache, index
                )
            )
            self._gemma_jitted_cached_call = function
        return function

    def _sampler_options(self, seed):
        options = {"temperature": 0.0, "top_k": None, "top_p": None, "seed": seed}
        sampler = self.sampler
        if isinstance(sampler, dict):
            options.update(sampler)
        elif sampler == "greedy":
            pass
        elif sampler == "top_k":
            options.update(temperature=1.0, top_k=50)
        elif sampler == "top_p":
            options.update(temperature=1.0, top_p=0.9)
        elif sampler == "random":
            options.update(temperature=1.0)
        elif callable(sampler):
            options["callable"] = sampler
        else:
            raise ValueError(f"Unsupported Gemma sampler: {sampler!r}")
        return options

    @staticmethod
    def _sample(logits, options, key):
        if options.get("callable") is not None:
            return int(options["callable"](logits, key))
        temperature = options.get("temperature", 0.0)
        if temperature is None or temperature <= 0:
            return int(jnp.argmax(logits))
        logits = jnp.asarray(logits, jnp.float32) / temperature
        top_k = options.get("top_k")
        if top_k is not None and top_k > 0:
            threshold = jax.lax.top_k(logits, min(int(top_k), logits.shape[-1]))[0][-1]
            logits = jnp.where(logits < threshold, -jnp.inf, logits)
        top_p = options.get("top_p")
        if top_p is not None and top_p < 1.0:
            order = jnp.argsort(logits)[::-1]
            sorted_logits = logits[order]
            cumulative = jnp.cumsum(jax.nn.softmax(sorted_logits))
            remove = cumulative > top_p
            remove = jnp.concatenate([jnp.zeros(1, dtype=bool), remove[:-1]])
            logits = logits.at[order].set(jnp.where(remove, -jnp.inf, sorted_logits))
        return int(jax.random.categorical(key, logits))

    def generate(self, inputs, max_length=None, end_token_id=None, seed=None):
        """Generate with a JAX KV-cache loop; string decoding runs on the host."""
        string_input = isinstance(inputs, (str, bytes)) or (
            isinstance(inputs, (list, tuple))
            and bool(inputs)
            and all(isinstance(value, (str, bytes)) for value in inputs)
        )
        single_string = isinstance(inputs, (str, bytes))
        if string_input:
            if self.preprocessor is None:
                raise ValueError("String generation requires a preprocessor")
            max_length = max_length or self.preprocessor.sequence_length
            inputs = self.preprocessor.generate_preprocess(
                inputs, sequence_length=max_length
            )
        elif not isinstance(inputs, dict):
            raise TypeError("generate expects strings or a token input dictionary")

        token_ids = np.asarray(inputs["token_ids"], dtype=np.int32)
        padding_mask = np.asarray(inputs["padding_mask"], dtype=bool)
        if token_ids.ndim == 1:
            token_ids = token_ids[None, :]
            padding_mask = padding_mask[None, :]
        if token_ids.shape != padding_mask.shape or token_ids.ndim != 2:
            raise ValueError("token_ids and padding_mask must have equal rank-2 shapes")
        max_length = max_length or token_ids.shape[1]
        if max_length < 1:
            raise ValueError("max_length must be positive")
        if end_token_id is None and self.preprocessor is not None:
            end_token_id = self.preprocessor.tokenizer.end_token_id

        options = self._sampler_options(seed)
        key = jax.random.PRNGKey(0 if seed is None else int(seed))
        cached_call = self._cached_function()
        output_ids = np.full(
            (token_ids.shape[0], max_length),
            self.preprocessor.tokenizer.pad_token_id if self.preprocessor else 0,
            dtype=np.int32,
        )
        output_mask = np.zeros_like(output_ids, dtype=bool)

        for batch_index, (row, mask) in enumerate(zip(token_ids, padding_mask)):
            prompt = row[mask]
            prompt_length = len(prompt)
            if prompt_length < 1:
                raise ValueError("Each generation prompt must contain a token")
            if prompt_length > max_length:
                raise ValueError("Prompt length exceeds max_length")
            output_ids[batch_index, :prompt_length] = prompt
            output_mask[batch_index, :prompt_length] = True
            cache = jnp.zeros(
                (
                    1,
                    self.backbone.num_layers,
                    2,
                    max_length,
                    self.backbone.num_key_value_heads,
                    self.backbone.head_dim,
                ),
                dtype=self.compute_dtype,
            )
            logits, _, cache = cached_call(
                jnp.asarray(prompt[None, :]), cache, jnp.asarray(0, jnp.int32)
            )
            for index in range(prompt_length, max_length):
                sample_key = jax.random.fold_in(
                    key, batch_index * max_length + index
                )
                next_id = self._sample(logits[0, -1], options, sample_key)
                output_ids[batch_index, index] = next_id
                output_mask[batch_index, index] = True
                if end_token_id is not None and next_id == end_token_id:
                    break
                if index + 1 < max_length:
                    logits, _, cache = cached_call(
                        jnp.asarray([[next_id]], dtype=jnp.int32),
                        cache,
                        jnp.asarray(index, dtype=jnp.int32),
                    )

        result = {"token_ids": output_ids, "padding_mask": output_mask}
        if string_input:
            text = self.preprocessor.generate_postprocess(result)
            return text[0] if single_string else text
        return result

    def generate_step(self, inputs, end_token_id=None):
        """Host-driven generation for an already packed batch."""
        return self.generate(
            inputs,
            max_length=np.asarray(inputs["token_ids"]).shape[-1],
            end_token_id=end_token_id,
        )

    def score(
        self,
        token_ids,
        padding_mask=None,
        scoring_mode="logits",
        layer_intercept_fn=None,
        target_ids=None,
    ):
        if scoring_mode not in ("logits", "loss"):
            raise ValueError("scoring_mode must be 'logits' or 'loss'")
        if scoring_mode == "loss" and target_ids is None:
            raise ValueError("target_ids are required when scoring_mode='loss'")
        if padding_mask is None:
            padding_mask = keras.ops.ones(keras.ops.shape(token_ids), dtype="bool")
        if layer_intercept_fn is None:
            layer_intercept_fn = lambda value, index: value
        x = self.backbone.token_embedding(token_ids)
        x = layer_intercept_fn(x, -1) * math.sqrt(self.backbone.hidden_dim)
        for i, transformer_layer in enumerate(self.backbone.transformer_layers):
            x = transformer_layer(x, padding_mask=padding_mask)
            x = layer_intercept_fn(x, i)
        x = self.backbone.layer_norm(x)
        logits = self.backbone.token_embedding(x, reverse=True)
        if scoring_mode == "logits":
            return logits
        loss_fn = keras.losses.SparseCategoricalCrossentropy(
            from_logits=True, reduction="none"
        )
        return loss_fn(target_ids, logits)

    @classmethod
    def from_preset(cls, preset, load_weights=True, **kwargs):
        backbone = cls.backbone_cls().from_preset(
            preset,
            load_weights=load_weights,
            **({"dtype": kwargs.pop("dtype")} if "dtype" in kwargs else {}),
        )
        if "preprocessor" in kwargs:
            preprocessor = kwargs.pop("preprocessor")
        else:
            tokenizer = GemmaTokenizer.from_preset(preset)
            preprocessor = cls.preprocessor_cls()(tokenizer=tokenizer)
        return cls(backbone=backbone, preprocessor=preprocessor, **kwargs)
