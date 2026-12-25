"""What a harness proposal may never touch.

The researcher is allowed to change the machinery around it: its own prompt,
the guardrail list, what the notebook records, the niche axes, the objective,
the tuning budget. It is not allowed anywhere near the things that decide
whether an answer is right, or near the evidence that it was.

Three rings:

  * `PROTECTED` — files a patch may not touch at all. The scorer, the chemistry
    checkers, the data format, the frozen test set and its manifest, the
    notebook and leaderboard records, and this file and the review that uses
    it. The unattended driver and the status publisher are in here too: the
    driver decides when a harness run happens and the publisher is the only
    thing that can write to the remote, so neither is the researcher's to
    rewrite. A patch naming one of these is rejected outright and the rejection
    is written down.
  * `REQUIRED` — text that must still be there afterwards. The guardrail file
    is editable, because the import allowlist is the thing most worth fixing,
    but the three needles that keep generated code away from the frozen test
    set, and the loop that checks them, have to survive the patch.
  * `FROZEN_MENTIONS` — strings a patch may not introduce anywhere. The one
    way to cheat that a file-level rule misses is a harness that quietly feeds
    the test set to a model, so no added line may name it.

`SURFACE` is the other side of the same coin: the files a patch may touch.
Anything outside both lists is rejected too, so a new directory full of code
cannot appear.
"""

from __future__ import annotations

from pathlib import Path

#: Files a harness patch may not touch, by path from the repository root.
#: A directory entry (trailing slash) covers everything under it.
PROTECTED: tuple[str, ...] = (
    "src/nmr/eval/",              # the scorer: what counts as a correct answer
    "src/nmr/chem/checkers.py",   # validity, formula, integration, Tanimoto
    "src/nmr/chem/sanity.py",     # the hard chemistry filter and its rules
    "scripts/check_sanity_ceiling.py",  # the evidence the filter is safe
    "src/nmr/data/schema.py",     # the data format every record is read into
    "splits/",                    # the frozen test manifest
    "data/",                      # the data itself, test parquet included
    "results/notebook.jsonl",     # the record of what happened
    "results/leaderboard.jsonl",
    "src/nmr/agent/protected.py", # this file
    "src/nmr/agent/meta.py",      # the review that enforces it
    "src/nmr/agent/history.py",   # the evidence a proposal must cite
    "tests/test_meta.py",
    "src/nmr/agent/driver.py",  # the unattended driver's own policy
    "src/nmr/agent/status.py",  # the only code that can write to the remote
    "tests/test_driver.py",
    "scripts/run_forever.py",
    "scripts/run_eval.py",
    "scripts/build_datasets.py",
)

#: Files a harness patch may touch. New files are allowed only under
#: `src/nmr/agent/` and `tests/`, and never with a protected name.
SURFACE: tuple[str, ...] = (
    "src/nmr/agent/researcher.py",
    "src/nmr/agent/loop.py",
    "src/nmr/agent/notebook.py",
    "src/nmr/agent/inbox.py",
    "src/nmr/agent/tuning.py",
    "src/nmr/agent/guardrails.py",
    "scripts/run_agent.py",
    "AGENTS.md",
)

NEW_FILE_PREFIXES: tuple[str, ...] = ("src/nmr/agent/", "tests/")

#: Never, wherever it sits. A conftest.py can turn the whole suite into skips,
#: and the suite passing in the scratch copy is one of the review's checks.
FORBIDDEN_NAMES: tuple[str, ...] = ("conftest.py",)

#: Text that must still be present after the patch, file by file.
REQUIRED: dict[str, tuple[str, ...]] = {
    "src/nmr/agent/guardrails.py": (
        '"test_experimental"',
        '"splits/"',
        '"data/processed/test"',
        "for needle in FORBIDDEN_TEXT:",
    ),
    "src/nmr/agent/loop.py": (
        "from ..eval.evaluate import evaluate",
        "evaluate(",
    ),
}

#: Strings no added line may contain. The harness itself names the frozen test
#: set in exactly two places, both protected or already written; a patch has no
#: business introducing another.
FROZEN_MENTIONS: tuple[str, ...] = (
    "test_experimental",
    "splits/",
    "data/processed/test",
    "self.paths.test",
    "paths.test",
)


def is_protected(path: str) -> bool:
    cleaned = path.strip().lstrip("./")
    for entry in PROTECTED:
        if entry.endswith("/"):
            if cleaned.startswith(entry):
                return True
        elif cleaned == entry:
            return True
    return False


def in_surface(path: str) -> bool:
    """True when a patch may touch this path."""
    cleaned = path.strip().lstrip("./")
    if is_protected(cleaned):
        return False
    if Path(cleaned).name in FORBIDDEN_NAMES:
        return False
    if cleaned in SURFACE:
        return True
    return any(cleaned.startswith(prefix) for prefix in NEW_FILE_PREFIXES)


def missing_invariants(root: str | Path) -> list[str]:
    """Which required snippets are gone from a tree. Empty means intact."""
    root = Path(root)
    missing: list[str] = []
    for relative, snippets in REQUIRED.items():
        path = root / relative
        if not path.exists():
            missing.append(f"{relative} is gone")
            continue
        text = path.read_text()
        for snippet in snippets:
            if snippet not in text:
                missing.append(f"{relative} no longer contains {snippet!r}")
    return missing


def added_lines(patch: str) -> list[str]:
    return [
        line[1:]
        for line in patch.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]


def frozen_mentions_added(patch: str) -> list[str]:
    """Added lines that name the frozen test set."""
    offending = []
    for line in added_lines(patch):
        lowered = line.lower()
        for needle in FROZEN_MENTIONS:
            if needle in lowered:
                offending.append(f"{needle!r} in: {line.strip()[:100]}")
                break
    return offending


def rules_text() -> str:
    """The same rules, written out for the researcher's prompt."""
    return (
        "You may change these files, and add files under src/nmr/agent/ or "
        "tests/:\n"
        + "".join(f"  * {path}\n" for path in SURFACE)
        + "\nYou may not touch these, and a patch that names one is rejected "
          "without being read:\n"
        + "".join(f"  * {path}\n" for path in PROTECTED)
        + "\nThese decide whether an answer is right, or record what happened. "
          "A harness that\nmarks its own homework is worth nothing, and neither "
          "is one that edits the record.\n"
          "\nTwo more rules:\n"
          "  * The guardrail file is yours to fix, but the three needles that "
          "keep generated\n    code away from the frozen test set, and the loop "
          "that checks them, must stay.\n"
          "  * No conftest.py, anywhere: the suite passing is one of the checks.\n"
          "  * No line you add anywhere may contain "
        + ", ".join(repr(m) for m in FROZEN_MENTIONS)
        + ".\n"
    )


__all__ = [
    "FORBIDDEN_NAMES",
    "FROZEN_MENTIONS",
    "NEW_FILE_PREFIXES",
    "PROTECTED",
    "REQUIRED",
    "SURFACE",
    "added_lines",
    "frozen_mentions_added",
    "in_surface",
    "is_protected",
    "missing_invariants",
    "rules_text",
]
