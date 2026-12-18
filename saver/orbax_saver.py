import jax
import keras
import orbax.checkpoint.experimental.v1 as ocp


def _flatten(tree, prefix=""):
    values = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            values.update(_flatten(value, f"{path}/"))
        else:
            values[path] = value
    return values


def _replicated_sharding():
    distribution = keras.distribution.distribution()
    if distribution is None:
        return None
    return jax.sharding.NamedSharding(
        distribution.device_mesh.backend_mesh, jax.sharding.PartitionSpec()
    )


def _abstract(tree, references):
    result = {}
    for key, value in tree.items():
        reference = references.get(key) if isinstance(references, dict) else None
        if isinstance(value, dict):
            result[key] = _abstract(value, reference)
        elif hasattr(value, "shape") and hasattr(value, "dtype"):
            sharding = getattr(reference, "sharding", None)
            if sharding is None:
                sharding = _replicated_sharding()
            result[key] = jax.ShapeDtypeStruct(
                value.shape,
                value.dtype,
                sharding=sharding,
            )
        else:
            result[key] = None
    return result


def load_orbax_state(model, step_dir, restore_training_state=True):
    variables = list(model.weights)
    if getattr(model, "optimizer", None) is not None:
        variables.extend(model.optimizer.variables)
    variables.extend(model.metrics_variables)
    reference_state = model.get_state_tree()
    metadata = ocp.metadata(step_dir, checkpointable_name="pytree").metadata
    if not restore_training_state:
        metadata = {
            key: value
            for key, value in metadata.items()
            if key in ("trainable_variables", "non_trainable_variables")
        }
    abstract = {
        key: _abstract(value, reference_state.get(key))
        for key, value in metadata.items()
    }
    context = ocp.Context()
    context.pytree.loading.partial_load = not restore_training_state
    with context:
        state = ocp.load_checkpointables(step_dir, {"pytree": abstract})["pytree"]
    values = {}
    for group in state.values():
        values.update(_flatten(group))

    missing = [
        variable.path
        for variable in model.weights
        if variable.path not in values and "seed_generator" not in variable.path
    ]
    if missing:
        raise ValueError(f"Missing variables in Orbax checkpoint: {missing[:20]}")

    for variable in variables:
        value = values.get(variable.path)
        if value is not None:
            variable.assign(value)
