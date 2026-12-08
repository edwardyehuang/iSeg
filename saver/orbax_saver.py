import jax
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


def _abstract(tree, references, prefix=""):
    result = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            result[key] = _abstract(value, references, f"{path}/")
        elif hasattr(value, "shape") and hasattr(value, "dtype"):
            reference = references.get(path)
            result[key] = jax.ShapeDtypeStruct(
                value.shape,
                value.dtype,
                sharding=getattr(reference, "sharding", None),
            )
        else:
            result[key] = None
    return result


def load_orbax_state(model, step_dir):
    variables = list(model.weights)
    if getattr(model, "optimizer", None) is not None:
        variables.extend(model.optimizer.variables)
    variables.extend(model.metrics_variables)
    references = {variable.path: variable.value for variable in variables}
    metadata = ocp.metadata(step_dir, checkpointable_name="pytree").metadata
    abstract = {
        key: _abstract(value, references) for key, value in metadata.items()
    }
    with ocp.Context():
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
