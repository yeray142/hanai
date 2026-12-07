"""Run the ``>>>`` examples in the public docstrings, so the API reference cannot drift from the code."""

import doctest
import importlib
import pkgutil

import pytest

import hanai

MODULES = sorted(
    name for _, name, _ in pkgutil.walk_packages(hanai.__path__, prefix="hanai.")
)


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples(name):
    module = importlib.import_module(name)
    result = doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS)
    assert result.failed == 0, f"{result.failed} docstring example(s) failed in {name}"
