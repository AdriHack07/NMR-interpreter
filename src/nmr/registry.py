"""Where models register themselves.

A new model does not need any change to the harness: put a file in
`src/nmr/models/experiments/`, decorate the class, and every script finds it.

    from nmr.models.base import BaseModel
    from nmr.registry import register_model

    @register_model("my_model")
    class MyModel(BaseModel):
        ...
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from typing import Callable, Iterable, Type

MODEL_REGISTRY: dict[str, Type] = {}
#: Why `nmr.models.library` could not be imported, if it could not. The
#: hand-built models need torch; the baselines and the harness do not, so a
#: missing torch must not stop `discover()` from returning anything at all.
_LIBRARY_IMPORT_ERROR: list[Exception] = []
# Where the agent loop writes the models it invents.
EXPERIMENTS_PACKAGE = "nmr.models.experiments"


def register_model(name: str) -> Callable[[Type], Type]:
    def wrap(cls: Type) -> Type:
        existing = MODEL_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            # Re-importing the same module is fine: the loop rewrites an
            # experiment file and imports it again. Two different modules
            # claiming one name is not.
            if existing.__module__ != cls.__module__:
                raise ValueError(
                    f"{name!r} is already registered by {existing.__module__}"
                )
        cls.name = name
        MODEL_REGISTRY[name] = cls
        return cls

    return wrap


def discover(extra_modules: Iterable[str] = ()) -> dict[str, Type]:
    """Import the baselines and every experiment module, so the registry is
    filled in. Safe to call more than once."""
    importlib.import_module("nmr.models.baselines")
    try:
        importlib.import_module("nmr.models.library")
    except Exception as error:  # a missing optional dependency, e.g. torch
        _LIBRARY_IMPORT_ERROR.append(error)
    try:
        package = importlib.import_module(EXPERIMENTS_PACKAGE)
    except ModuleNotFoundError:
        package = None
    if package is not None:
        for info in pkgutil.iter_modules(package.__path__):
            if info.name.startswith("_"):
                continue
            importlib.import_module(f"{EXPERIMENTS_PACKAGE}.{info.name}")
    for module in extra_modules:
        importlib.import_module(module)
    return dict(MODEL_REGISTRY)


def get_model(name: str) -> Type:
    if name not in MODEL_REGISTRY:
        discover()
    try:
        return MODEL_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown model {name!r}; have {sorted(MODEL_REGISTRY)}"
        ) from None


def experiments_dir() -> Path:
    return Path(__file__).resolve().parent / "models" / "experiments"


__all__ = [
    "EXPERIMENTS_PACKAGE",
    "MODEL_REGISTRY",
    "discover",
    "experiments_dir",
    "get_model",
    "register_model",
]
