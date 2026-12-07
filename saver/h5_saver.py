from iseg.utils.hdf5_utils import load_weights_from_hdf5_group_by_name_v2


def load_h5_weight_by_name(model, path, skip_mismatch=False):
    model.load_weights(path, by_name=True, skip_mismatch=skip_mismatch)


def load_weights_from_hdf5_group_by_name_v3(group, model, skip_mismatch=False):
    return load_weights_from_hdf5_group_by_name_v2(
        group, model, skip_mismatch=skip_mismatch
    )
