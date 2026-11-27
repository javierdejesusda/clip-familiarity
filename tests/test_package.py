import importlib


def test_the_package_imports():
    module = importlib.import_module("clipfam")
    assert module.__doc__
