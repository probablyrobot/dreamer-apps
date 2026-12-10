"""Loaded by Python at start-up when train-wrap put this folder on
PYTHONPATH: adds train-wrap's hooks, then hands over to the
sitecustomize this one stands in front of, if there is one."""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))

if os.environ.get("TRAIN_WRAP_RUN"):
    try:
        import train_wrap
        train_wrap.install()
    except Exception:  # a training starts whatever happens here
        pass

# The environment's own sitecustomize, which this one would otherwise hide.
try:
    import importlib.machinery
    import importlib.util

    _rest = [p for p in sys.path if os.path.abspath(p or ".") != _here]
    _spec = importlib.machinery.PathFinder.find_spec("sitecustomize", _rest)
    if _spec is not None and _spec.loader is not None and os.path.abspath(_spec.origin or "") != os.path.abspath(__file__):
        _module = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_module)
except Exception:
    pass
