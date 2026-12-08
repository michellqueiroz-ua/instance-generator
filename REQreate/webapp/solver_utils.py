"""Old import path, kept so existing scripts keep working: the solver helpers are not part of
the desktop app and now live in ``REQreate.solver_utils``."""
import sys as _sys

from REQreate import solver_utils as _solver_utils

_sys.modules[__name__] = _solver_utils
