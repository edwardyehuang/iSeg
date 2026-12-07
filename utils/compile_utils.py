def autograph_do_not_convert(func=None):
    if func is None:
        return autograph_do_not_convert
    return func
