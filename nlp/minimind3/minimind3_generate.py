import jax
import jax.numpy as jnp
import numpy as np


def _apply_top_k(logits, top_k):
    if top_k is None or top_k <= 0:
        return logits
    k = min(int(top_k), logits.shape[-1])
    kth_values = jax.lax.top_k(logits, k)[0][:, -1:]
    return jnp.where(logits < kth_values, -jnp.inf, logits)


def _apply_top_p(logits, top_p):
    if top_p is None or top_p >= 1.0:
        return logits
    sorted_indices = jnp.argsort(logits, axis=-1)[:, ::-1]
    sorted_logits = jnp.take_along_axis(logits, sorted_indices, axis=-1)
    cumulative_probs = jnp.cumsum(
        jax.nn.softmax(sorted_logits, axis=-1), axis=-1
    )
    sorted_mask = cumulative_probs > top_p
    sorted_mask = jnp.concatenate(
        [jnp.zeros_like(sorted_mask[:, :1]), sorted_mask[:, :-1]], axis=-1
    )
    sorted_logits = jnp.where(sorted_mask, -jnp.inf, sorted_logits)
    inverse_indices = jnp.argsort(sorted_indices, axis=-1)
    return jnp.take_along_axis(sorted_logits, inverse_indices, axis=-1)


def sample_next_token(
    logits,
    temperature=0.85,
    top_p=0.95,
    top_k=50,
    rng_key=None,
    seed=None,
):
    """Sample `[batch, 1]` token ids using temperature, top-k, then top-p."""
    logits = jnp.asarray(logits, dtype=jnp.float32)
    if temperature is not None and temperature <= 0:
        return jnp.argmax(logits, axis=-1)[:, None]
    if temperature is None or temperature <= 0:
        raise ValueError("temperature must be positive or <= 0 for greedy decoding")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    logits = logits / temperature
    logits = _apply_top_k(logits, top_k)
    logits = _apply_top_p(logits, top_p)
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0 if seed is None else seed)
    return jax.random.categorical(rng_key, logits, axis=-1)[:, None]


def _get_compiled_fns(model):
    """Return model-local jitted prefill and cached decode functions."""
    fns = getattr(model, "_minimind3_compiled_fns", None)
    if fns is None:
        prefill_fn = jax.jit(
            lambda input_ids: model(input_ids, caches=None, start_pos=0)
        )
        decode_fn = jax.jit(
            lambda token_id, caches, start_pos: model(
                token_id, caches=caches, start_pos=start_pos
            )
        )
        fns = (prefill_fn, decode_fn)
        model._minimind3_compiled_fns = fns
    return fns


def generate(
    model,
    input_ids,
    max_new_tokens=512,
    temperature=0.85,
    top_p=0.95,
    top_k=50,
    eos_token_id=2,
    seed=None,
    use_cache=True,
):
    """Generate one sequence and return token ids excluding the prompt."""
    if not input_ids:
        raise ValueError("input_ids must contain at least one token")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if max_new_tokens == 0:
        return []
    if not model.built:
        model.build_model()

    prompt_len = len(input_ids)
    ids = jnp.asarray([input_ids], dtype=jnp.int32)
    key = jax.random.PRNGKey(0 if seed is None else seed)
    generated = []

    if use_cache:
        prefill_fn, decode_fn = _get_compiled_fns(model)
        logits, caches = prefill_fn(ids)

    for step in range(max_new_tokens):
        if not use_cache:
            logits, _ = model(ids, caches=None, start_pos=0)
        next_token = sample_next_token(
            logits[:, -1, :],
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            rng_key=jax.random.fold_in(key, step),
        )
        next_id = int(np.asarray(next_token)[0, 0])
        generated.append(next_id)
        if eos_token_id is not None and next_id == eos_token_id:
            break
        if step + 1 == max_new_tokens:
            break
        if use_cache:
            logits, caches = decode_fn(
                jnp.asarray([[next_id]], dtype=jnp.int32),
                caches,
                jnp.asarray(prompt_len + step, dtype=jnp.int32),
            )
        else:
            ids = jnp.concatenate(
                [ids, jnp.asarray([[next_id]], dtype=jnp.int32)], axis=1
            )
    return generated
