# ===================================================================
# MIT License
# Copyright (c) 2023 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================


def _set_lr_multiplier(weights, rate):
    if isinstance(weights, tuple):
        weights = list(weights)
    if not isinstance(weights, list):
        weights = [weights]

    for weight in weights:
        weight.lr_multiplier = rate
        if hasattr(weight, "values"):
            for sub_weight in weight.values:
                sub_weight.lr_multiplier = rate


def decay_layers_lr(layers=[], weights=[], rate=0.99):

    num_layers = len(layers)

    for i in range(num_layers):

        layer = layers[i]
        current_rate = rate ** (num_layers - i - 2)

        if isinstance(layer, tuple):
            layer = list(layer)

        if not isinstance(layer, list):
            layer = [layer]

        for sub_layer in layer:
            print(f"decay lr for {sub_layer.name} with rate = {current_rate}")

            for variable in sub_layer.trainable_weights:
                current_lr_multiplier = current_rate

                if hasattr(variable, "lr_multiplier"):
                    current_lr_multiplier *= variable.lr_multiplier
                    print(
                        f"Found existing lr_multiplier = {variable.lr_multiplier}, "
                        f"set new lr_multiplier = {current_lr_multiplier}"
                    )

                _set_lr_multiplier(variable, current_lr_multiplier)

    current_rate = rate ** (num_layers - 1)

    for weight in weights:
        current_lr_multiplier = weight.lr_multiplier if hasattr(weight, "lr_multiplier") else 1.0
        _set_lr_multiplier(weight, current_lr_multiplier * current_rate)
