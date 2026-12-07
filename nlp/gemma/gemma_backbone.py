# Copyright 2024 The KerasNLP Authors
# Licensed under the Apache License, Version 2.0.

import copy
import json
import math
import os

import keras

from iseg.nlp.gemma.gemma_decoder_block import GemmaDecoderBlock
from iseg.nlp.gemma.gemma_presets import backbone_presets
from iseg.nlp.gemma.rms_normalization import RMSNormalization


class ReversibleEmbedding(keras.layers.Layer):
    """Token embedding that can also project hidden states to vocabulary logits."""

    def __init__(
        self,
        input_dim,
        output_dim,
        tie_weights=True,
        embeddings_initializer="glorot_uniform",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.tie_weights = tie_weights
        self.embeddings_initializer = keras.initializers.get(embeddings_initializer)

    def build(self, input_shape):
        self.embeddings = self.add_weight(
            name="embeddings",
            shape=(self.input_dim, self.output_dim),
            initializer=self.embeddings_initializer,
            trainable=True,
        )
        if not self.tie_weights:
            self.reverse_embeddings = self.add_weight(
                name="reverse_embeddings",
                shape=(self.output_dim, self.input_dim),
                initializer=self.embeddings_initializer,
                trainable=True,
            )
        self.built = True

    def call(self, inputs, reverse=False):
        if reverse:
            kernel = (
                keras.ops.transpose(self.embeddings)
                if self.tie_weights
                else self.reverse_embeddings
            )
            return keras.ops.matmul(inputs, kernel)
        ids = keras.ops.cast(inputs, "int32")
        return keras.ops.take(self.embeddings, ids, axis=0)

    def get_config(self):
        return {
            **super().get_config(),
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "tie_weights": self.tie_weights,
            "embeddings_initializer": keras.initializers.serialize(
                self.embeddings_initializer
            ),
        }


class GemmaBackbone(keras.Model):
    """Gemma transformer backbone implemented with public Keras 3 APIs."""

    def __init__(
        self,
        vocabulary_size,
        num_layers,
        num_query_heads,
        num_key_value_heads,
        hidden_dim,
        intermediate_dim,
        head_dim,
        layer_norm_epsilon=1e-6,
        dropout=0,
        dtype=None,
        **kwargs,
    ):
        self.vocabulary_size = vocabulary_size
        self.num_layers = num_layers
        self.num_query_heads = num_query_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.head_dim = head_dim
        self.layer_norm_epsilon = layer_norm_epsilon
        self.dropout = dropout

        self.token_embedding = ReversibleEmbedding(
            input_dim=vocabulary_size,
            output_dim=hidden_dim,
            tie_weights=True,
            embeddings_initializer=keras.initializers.VarianceScaling(
                scale=1.0,
                mode="fan_in",
                distribution="untruncated_normal",
                seed=None,
            ),
            dtype=dtype,
            name="token_embedding",
        )
        self.transformer_layers = [
            GemmaDecoderBlock(
                intermediate_dim=intermediate_dim,
                hidden_dim=hidden_dim,
                num_query_heads=num_query_heads,
                head_dim=head_dim,
                num_key_value_heads=num_key_value_heads,
                dropout=dropout,
                dtype=dtype,
                name=f"decoder_block_{i}",
            )
            for i in range(num_layers)
        ]
        self.layer_norm = RMSNormalization(
            epsilon=layer_norm_epsilon, dtype=dtype, name="final_normalization"
        )

        token_ids = keras.Input(shape=(None,), dtype="int32", name="token_ids")
        padding_mask = keras.Input(shape=(None,), dtype="bool", name="padding_mask")
        x = self.token_embedding(token_ids) * math.sqrt(hidden_dim)
        for transformer_layer in self.transformer_layers:
            x = transformer_layer(x, padding_mask=padding_mask)
        sequence_output = self.layer_norm(x)
        super().__init__(
            inputs={"token_ids": token_ids, "padding_mask": padding_mask},
            outputs=sequence_output,
            dtype=dtype,
            **kwargs,
        )

    def get_config(self):
        return {
            "name": self.name,
            "dtype": self.dtype_policy.name,
            "vocabulary_size": self.vocabulary_size,
            "num_layers": self.num_layers,
            "num_query_heads": self.num_query_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "hidden_dim": self.hidden_dim,
            "intermediate_dim": self.intermediate_dim,
            "head_dim": self.head_dim,
            "layer_norm_epsilon": self.layer_norm_epsilon,
            "dropout": self.dropout,
        }

    @classmethod
    def presets(cls):
        return copy.deepcopy(backbone_presets)

    @classmethod
    def from_preset(cls, preset, load_weights=True, **kwargs):
        """Load a downloaded preset directory using JSON and Keras weights."""
        if not os.path.isdir(preset):
            if preset in backbone_presets:
                raise ValueError(
                    f"Preset {preset!r} is a remote Kaggle handle. Download it to "
                    "a local directory first; remote KerasNLP preset resolution "
                    "is not available."
                )
            raise FileNotFoundError(f"Gemma preset directory not found: {preset}")
        config_path = os.path.join(preset, "config.json")
        with open(config_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        config = dict(payload.get("config", payload))
        config.update(kwargs)
        model = cls(**config)
        if load_weights:
            weights_path = os.path.join(preset, "model.weights.h5")
            if not os.path.isfile(weights_path):
                raise FileNotFoundError(f"Gemma weights not found: {weights_path}")
            model.load_weights(weights_path)
        return model

    @staticmethod
    def get_layout_map(device_mesh, model_parallel_dim_name="model"):
        if not isinstance(device_mesh, keras.distribution.DeviceMesh):
            raise ValueError(
                "Invalid device_mesh type. Expected `keras.distribution.DeviceMesh`, "
                f"got {type(device_mesh)}"
            )
        if model_parallel_dim_name not in device_mesh.axis_names:
            raise ValueError(
                f"{model_parallel_dim_name} is not found in device_mesh.axis_names: "
                f"{device_mesh.axis_names}"
            )
        model_dim = model_parallel_dim_name
        layout_map = keras.distribution.LayoutMap(device_mesh)
        layout_map["token_embedding/embeddings"] = (None, model_dim)
        layout_map["decoder_block.*attention.*(query|key|value).*kernel"] = (
            None,
            model_dim,
            None,
        )
        layout_map["decoder_block.*attention_output.*kernel"] = (
            None,
            None,
            model_dim,
        )
        layout_map["decoder_block.*ffw_gating.*kernel"] = (model_dim, None)
        layout_map["decoder_block.*ffw_linear.*kernel"] = (None, model_dim)
        return layout_map
