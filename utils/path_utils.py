import os
from pathlib import PurePosixPath


def normalize_user_path(path, home=None):
    if path is None:
        return None

    path = os.fspath(path)
    home = os.path.expanduser("~") if home is None else os.fspath(home)

    if path == "~":
        return home
    if path.startswith("~/"):
        return os.path.join(home, path[2:])

    expanded = os.path.expanduser(path)
    parts = PurePosixPath(expanded).parts
    if len(parts) >= 3 and parts[0] == "/" and parts[1] == "home" and parts[2]:
        return os.path.join(home, *parts[3:])
    return expanded
