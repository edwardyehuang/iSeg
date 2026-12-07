import json
import os
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from iseg.nlp.gemma import GemmaBackbone, GemmaCausalLM, GemmaCausalLMPreprocessor


def small_backbone():
    return GemmaBackbone(
        vocabulary_size=32,
        num_layers=2,
        num_query_heads=4,
        num_key_value_heads=2,
        hidden_dim=16,
        intermediate_dim=32,
        head_dim=4,
    )


class FakeTokenizer:
    start_token_id = 1
    end_token_id = 2
    pad_token_id = 0

    def __call__(self, inputs):
        if isinstance(inputs, str):
            return np.asarray([ord(value) % 20 + 3 for value in inputs], np.int32)
        return [self(value) for value in inputs]

    def detokenize(self, ids):
        return " ".join(str(int(value)) for value in ids)


class GemmaTest(unittest.TestCase):
    def test_forward_backward_cache_generate_and_preset(self):
        backbone = small_backbone()
        model = GemmaCausalLM(backbone)
        inputs = {
            "token_ids": jnp.asarray([[1, 2, 3, 4], [4, 3, 2, 1]], jnp.int32),
            "padding_mask": jnp.ones((2, 4), dtype=bool),
        }
        logits = model(inputs)
        self.assertEqual(logits.shape, (2, 4, 32))
        self.assertTrue(np.isfinite(np.asarray(logits)).all())
        cache = jnp.zeros((2, 2, 2, 4, 2, 4), dtype=model.compute_dtype)
        cached_logits, _, _ = model.call_with_cache(inputs["token_ids"], cache, 0)
        np.testing.assert_allclose(
            np.asarray(cached_logits), np.asarray(logits), rtol=1e-5, atol=1e-6
        )

        trainable = [variable.value for variable in model.trainable_variables]
        non_trainable = [variable.value for variable in model.non_trainable_variables]

        def loss_fn(variables):
            outputs, _ = model.stateless_call(
                variables, non_trainable, inputs, training=True
            )
            return jnp.mean(jnp.square(outputs))

        loss, gradients = jax.value_and_grad(loss_fn)(trainable)
        self.assertTrue(np.isfinite(np.asarray(loss)))
        self.assertEqual(len(gradients), 20)
        self.assertTrue(all(np.isfinite(np.asarray(g)).all() for g in gradients))
        self.assertTrue(any(np.any(np.asarray(g) != 0) for g in gradients))

        generated = model.generate(
            {
                "token_ids": np.asarray([[1, 2, 3, 0, 0, 0]], np.int32),
                "padding_mask": np.asarray([[1, 1, 1, 0, 0, 0]], bool),
            },
            max_length=6,
            seed=3,
        )
        self.assertEqual(generated["token_ids"].shape, (1, 6))
        self.assertTrue(generated["padding_mask"].all())
        regenerated = model(
            {
                "token_ids": jnp.asarray(generated["token_ids"]),
                "padding_mask": jnp.asarray(generated["padding_mask"]),
            }
        )
        self.assertTrue(np.isfinite(np.asarray(regenerated)).all())

        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, "config.json"), "w") as handle:
                json.dump({"config": backbone.get_config()}, handle)
            backbone.save_weights(os.path.join(directory, "model.weights.h5"))
            restored = GemmaBackbone.from_preset(directory)
            restored_logits = restored(inputs)
            np.testing.assert_allclose(
                np.asarray(restored_logits),
                np.asarray(backbone(inputs)),
                rtol=1e-5,
                atol=1e-6,
            )

    def test_causal_preprocessor_host_boundary(self):
        preprocessor = GemmaCausalLMPreprocessor(FakeTokenizer(), sequence_length=6)
        features, targets, weights = preprocessor("ab")
        np.testing.assert_array_equal(features["token_ids"], [1, 20, 21, 2, 0, 0])
        np.testing.assert_array_equal(targets, [20, 21, 2, 0, 0, 0])
        np.testing.assert_array_equal(features["padding_mask"], [1, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(weights, [1, 1, 1, 0, 0, 0])

        packed = preprocessor.generate_preprocess(["a", "b"], sequence_length=5)
        np.testing.assert_array_equal(packed["token_ids"][0], [1, 20, 0, 0, 0])
        np.testing.assert_array_equal(packed["padding_mask"][0], [1, 1, 0, 0, 0])
        text = preprocessor.generate_postprocess(
            {
                "token_ids": np.asarray([[1, 20, 2, 0, 0]], np.int32),
                "padding_mask": np.asarray([[1, 1, 1, 0, 0]], bool),
            }
        )
        self.assertEqual(text, ["20"])


if __name__ == "__main__":
    unittest.main()
