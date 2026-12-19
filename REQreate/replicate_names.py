"""Replicate numbers in generated instance file names (<base>_<n>.json)."""

import os
import re

_REPLICATE_FILENAME = re.compile(r"^(?P<base>.+)_(?P<rep>\d+)\.json$")


def split_replicate_filename(filename):
    """Split '<base>_<n>.json' into ('<base>.json', n); None for other files.

    Works for any number of replicates (the old code only stripped _1 to _10).
    """
    m = _REPLICATE_FILENAME.match(os.path.basename(filename))
    if m is None:
        return None
    return m.group("base") + ".json", int(m.group("rep"))
