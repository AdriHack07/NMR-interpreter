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

# Builtins that would defeat the import check or stall an unattended run.
# Only a bare call counts: `eval(...)` is banned, `model.eval()` is not. The
# list is deliberately short. getattr/setattr, vars, globals and torch.compile
# are ordinary code and grant nothing that the allowed imports do not already
# allow; banning them only threw away working models. A bare `compile()` is
# inert without eval or exec, both of which are banned, so it is allowed too.
FORBIDDEN_CALLS = {"eval", "exec", "open", "__import__", "input"}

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
            # Only a bare name, never an attribute: `re.compile`, `torch.compile`
            # and `module.eval()` are normal code and must not be rejected.
            target = node.func
            if isinstance(target, ast.Name) and target.id in FORBIDDEN_CALLS:
                reasons.append(
                    f"the code calls the builtin {target.id}(), which is not allowed"
                )

    has_model = any(
        isinstance(node, ast.ClassDef)
        and any(_decorator_name(d) == "register_model" for d in node.decorator_list)
        for node in ast.walk(tree)
    )
    if not has_model:
        reasons.append("no class is decorated with @register_model")

    return Verdict(not reasons, _unique(reasons))


def _unique(reasons: list[str]) -> list[str]:
    """One line per distinct problem: four copies of the same complaint taught
    the researcher nothing and made the next prompt longer."""
    seen: list[str] = []
    for reason in reasons:
        if reason not in seen:
            seen.append(reason)
    return seen


def rules_text() -> str:
    """The checks above, written out for the researcher's prompt.

    Generated from the same constants the check uses, so the prompt can never
    ban something the check allows or allow something the check rejects. Three
    proposals were thrown away for breaking rules the prompt never stated.
    """
    modules = ", ".join(sorted(ALLOWED_IMPORTS - {"nmr", "np", "__future__"}))
    builtins = ", ".join(f"{name}()" for name in sorted(FORBIDDEN_CALLS))
    return (
        "Your code is read by a static check before it is imported. It is\n"
        "rejected, and the run wasted, if it breaks any of these:\n"
        "\n"
        f"  * Import only these: {modules}, and nmr itself.\n"
        "    Anything else, os and sys included, is rejected.\n"
        f"  * Do not call these builtins: {builtins}.\n"
        "    Calling a method of the same name is fine: model.eval(),\n"
        "    re.compile(...) and torch.compile(...) all pass. So do\n"
        "    getattr, setattr and vars.\n"
        "  * No network, no subprocesses, no reading or writing files.\n"
        "  * Never mention or read data/processed/test_experimental.parquet\n"
        "    or anything under splits/. The harness scores you on the frozen\n"
        "    test set; touching it invalidates the result.\n"
        "  * Exactly one class decorated with @register_model.\n"
    )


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


__all__ = ["ALLOWED_IMPORTS", "FORBIDDEN_CALLS", "FORBIDDEN_IMPORTS",
           "Verdict", "check", "rules_text"]
