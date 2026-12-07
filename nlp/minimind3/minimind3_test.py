import os
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from iseg.nlp.minimind3 import MiniMind3Config, MiniMind3Model, generate
from iseg.nlp.minimind3.minimind3_tokenizer import MiniMind3Tokenizer
from iseg.nlp.minimind3.tools.convert_weights import convert


def small_config():
    return MiniMind3Config(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=32,
    )


class MiniMind3Test(unittest.TestCase):
    def test_forward_backward_cache_and_jit(self):
        model = MiniMind3Model(small_config()).build_model()
        ids = jnp.asarray([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=jnp.int32)
        full_logits, _ = model(ids)
        self.assertEqual(full_logits.shape, (2, 4, 32))
        self.assertTrue(np.isfinite(np.asarray(full_logits)).all())

        _, caches = model(ids[:, :3])
        cached_logits, _ = model(ids[:, 3:], caches=caches, start_pos=3)
        np.testing.assert_allclose(
            np.asarray(cached_logits[:, -1]),
            np.asarray(full_logits[:, -1]),
            rtol=1e-5,
            atol=1e-6,
        )
        jitted_logits, _ = jax.jit(lambda value: model(value))(ids)
        np.testing.assert_allclose(
            np.asarray(jitted_logits), np.asarray(full_logits), rtol=1e-5, atol=1e-6
        )

        trainable = [variable.value for variable in model.trainable_variables]
        non_trainable = [variable.value for variable in model.non_trainable_variables]

        def loss_fn(variables):
            (logits, _), _ = model.stateless_call(
                variables, non_trainable, ids, training=True
            )
            return jnp.mean(jnp.square(logits))

        loss, gradients = jax.value_and_grad(loss_fn)(trainable)
        self.assertTrue(np.isfinite(np.asarray(loss)))
        self.assertEqual(len(gradients), 24)
        self.assertTrue(all(np.isfinite(np.asarray(g)).all() for g in gradients))
        self.assertTrue(any(np.any(np.asarray(g) != 0) for g in gradients))

    def test_generate_and_chat_prompt(self):
        model = MiniMind3Model(small_config()).build_model()
        uncached = generate(
            model, [1, 2, 3], max_new_tokens=3, temperature=0, use_cache=False
        )
        cached = generate(
            model, [1, 2, 3], max_new_tokens=3, temperature=0, use_cache=True
        )
        self.assertEqual(cached, uncached)
        sampled = generate(
            model,
            [1, 2, 3],
            max_new_tokens=2,
            temperature=0.8,
            top_k=5,
            top_p=0.9,
            seed=7,
        )
        self.assertEqual(len(sampled), 2)
        self.assertTrue(all(0 <= value < 32 for value in sampled))

        tokenizer = object.__new__(MiniMind3Tokenizer)
        prompt = tokenizer.build_chat_prompt([{"role": "user", "content": "hello"}])
        self.assertEqual(
            prompt,
            "<|im_start|>user\nhello<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )

    def test_small_weight_conversion_and_roundtrip(self):
        config = small_config()
        rng = np.random.default_rng(11)

        def values(shape):
            return rng.normal(0, 0.02, shape).astype(np.float32)

        weights = {"model.embed_tokens.weight": values((32, 16))}
        for index in range(2):
            prefix = f"model.layers.{index}"
            weights.update(
                {
                    f"{prefix}.input_layernorm.weight": values((16,)),
                    f"{prefix}.self_attn.q_proj.weight": values((16, 16)),
                    f"{prefix}.self_attn.k_proj.weight": values((8, 16)),
                    f"{prefix}.self_attn.v_proj.weight": values((8, 16)),
                    f"{prefix}.self_attn.o_proj.weight": values((16, 16)),
                    f"{prefix}.self_attn.q_norm.weight": values((4,)),
                    f"{prefix}.self_attn.k_norm.weight": values((4,)),
                    f"{prefix}.post_attention_layernorm.weight": values((16,)),
                    f"{prefix}.mlp.gate_proj.weight": values((32, 16)),
                    f"{prefix}.mlp.up_proj.weight": values((32, 16)),
                    f"{prefix}.mlp.down_proj.weight": values((16, 32)),
                }
            )
        weights["model.norm.weight"] = values((16,))
        with tempfile.TemporaryDirectory() as directory:
            npz_path = os.path.join(directory, "weights.npz")
            weights_path = os.path.join(directory, "model.weights.h5")
            np.savez(npz_path, **weights)
            convert(npz_path, weights_path, config=config)
            restored = MiniMind3Model(config).build_model()
            restored.load_weights(weights_path)
            logits, _ = restored(np.asarray([[1, 2, 3]], dtype=np.int32))
            self.assertEqual(logits.shape, (1, 3, 32))
            self.assertTrue(np.isfinite(np.asarray(logits)).all())
            self.assertTrue(os.path.getsize(weights_path) > 0)


if __name__ == "__main__":
    unittest.main()
