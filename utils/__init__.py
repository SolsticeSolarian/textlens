"""Apply compatibility patches before any NLP imports.

Python 3.11+ removes inspect.getargspec; Python 3.12+ drops pkg_resources.
Both are required by pymorphy2 (used internally by natasha).
"""
import importlib.metadata
import inspect
import sys
import types
from collections import namedtuple

# ── inspect.getargspec compat (removed in Python 3.11) ──────────────────────
if not hasattr(inspect, "getargspec"):
    _ArgSpec = namedtuple("ArgSpec", ["args", "varargs", "keywords", "defaults"])
    inspect.getargspec = lambda f: _ArgSpec(*inspect.getfullargspec(f)[:4])

# ── pkg_resources shim (removed from stdlib in Python 3.14) ─────────────────
if "pkg_resources" not in sys.modules:
    class _FakeEP:
        def __init__(self, ep):
            self.name = ep.name
            self._ep = ep

        def load(self):
            return self._ep.load()

    class _WorkingSet:
        def iter_entry_points(self, group, name=None):
            try:
                eps = importlib.metadata.entry_points(group=group)
            except TypeError:
                eps = importlib.metadata.entry_points().get(group, [])
            for e in eps:
                if name is None or e.name == name:
                    yield _FakeEP(e)

    _pkg = types.ModuleType("pkg_resources")
    _pkg.WorkingSet = _WorkingSet
    _pkg.iter_entry_points = lambda g, n=None: list(_WorkingSet().iter_entry_points(g, n))
    sys.modules["pkg_resources"] = _pkg
