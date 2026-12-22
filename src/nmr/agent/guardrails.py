"""Checks on the code a researcher writes, before any of it is imported.

Two jobs:

  1. Keep the frozen test set honest. A model that reads the test file, or
     looks at a record's `smiles`, could score well and mean nothing.
  2. Keep the loop's machine safe. Generated code runs unattended, so no
     network, no subprocesses, no writing to disk, no imports outside the
     allowed set.

This is a static check on the source text. It is deliberately strict: a
rejected proposal costs one run, an accepted bad one costs the whole
leaderboard.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

ALLOWED_IMPORTS = {
    "nmr", "numpy", "np", "pandas", "rdkit", "selfies", "torch",
    "math", "random", "collections", "dataclasses", "itertools", "functools",
    "typing", "json", "re", "heapq", "statistics", "time", "abc", "copy",
    "enum", "warnings", "__future__",
}

FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib", "urllib",
    "requests", "http", "ftplib", "ctypes", "importlib", "pickle", "builtins",
    "multiprocessing", "threading", "tempfile", "glob", "io", "webbrowser",
    "sqlite3", "asyncio", "signal", "resource", "pty", "platform",
}

FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "__import__", "input",
                   "globals", "locals", "vars", "getattr", "setattr", "delattr"}

# Anything that would let a model see the answers.
FORBIDDEN_TEXT = (
    "test_experimental",
    "splits/",
    "data/processed/test",
)


@dataclass
class Verdict:
    ok: bool
    reasons: list[str]

    def __bool__(self) -> bool:
        return self.ok

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)


def check(source: str) -> Verdict:
    reasons: list[str] = []

    if not source.strip():
        return Verdict(False, ["the proposal contained no code"])

    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return Verdict(False, [f"the code does not parse: {error}"])

    lowered = source.lower()
    for needle in FORBIDDEN_TEXT:
        if needle in lowered:
            reasons.append(f"the code mentions {needle!r}, which is the frozen test set")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                reasons += _check_module(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import, stays inside the package
                continue
            reasons += _check_module(node.module or "")
        elif isinstance(node, ast.Call):
            target = node.func
            name = (
                target.id if isinstance(target, ast.Name)
                else target.attr if isinstance(target, ast.Attribute)
                else None
            )
            if name in FORBIDDEN_CALLS:
                reasons.append(f"the code calls {name}(), which is not allowed")

    has_model = any(
        isinstance(node, ast.ClassDef)
        and any(_decorator_name(d) == "register_model" for d in node.decorator_list)
        for node in ast.walk(tree)
    )
    if not has_model:
        reasons.append("no class is decorated with @register_model")

    return Verdict(not reasons, reasons)


def _check_module(module: str) -> list[str]:
    root = module.split(".")[0]
    if root in FORBIDDEN_IMPORTS:
        return [f"the code imports {root}, which is not allowed"]
    if root and root not in ALLOWED_IMPORTS:
        return [f"the code imports {root}, which is not on the allowed list"]
    return []


def _decorator_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


__all__ = ["ALLOWED_IMPORTS", "FORBIDDEN_IMPORTS", "Verdict", "check"]
