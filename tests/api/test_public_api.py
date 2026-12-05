"""Checks on the public API: one import path per class, and a docstring on everything public."""

import inspect

import pytest

import hanai

SUBPACKAGES = [hanai.encoders, hanai.operations, hanai.qnn, hanai.layers, hanai.resources]


def _public_symbols():
    for module in SUBPACKAGES:
        for name in module.__all__:
            yield module, name, getattr(module, name)


def test_version_is_set():
    assert hanai.__version__ != "0.0.0"


@pytest.mark.parametrize("module", SUBPACKAGES, ids=lambda m: m.__name__)
def test_all_names_resolve(module):
    for name in module.__all__:
        assert hasattr(module, name), f"{module.__name__}.__all__ lists missing name {name!r}"


def test_base_qnn_is_exported():
    from hanai.qnn import BaseQNN
    from hanai.layers import QuanvolutionalLayer

    assert issubclass(QuanvolutionalLayer, BaseQNN)


def test_one_public_import_path_per_symbol():
    seen = {}
    for module, name, obj in _public_symbols():
        assert id(obj) not in seen, (
            f"{name} is exported from both {seen[id(obj)]} and {module.__name__}"
        )
        seen[id(obj)] = module.__name__


@pytest.mark.parametrize(
    "module,name,obj",
    list(_public_symbols()),
    ids=[f"{m.__name__}.{n}" for m, n, _ in _public_symbols()],
)
def test_public_symbol_has_docstring(module, name, obj):
    assert inspect.getdoc(obj), f"{module.__name__}.{name} has no docstring"
    if inspect.isclass(obj):
        for attr, member in vars(obj).items():
            if attr.startswith("_") and attr != "__call__":
                continue
            if inspect.isfunction(member) or isinstance(member, property):
                assert inspect.getdoc(getattr(obj, attr)), f"{name}.{attr} has no docstring"


@pytest.mark.parametrize("module", [hanai, *SUBPACKAGES], ids=lambda m: m.__name__)
def test_module_has_docstring(module):
    assert inspect.getdoc(module)
