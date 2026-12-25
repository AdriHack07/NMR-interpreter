"""A harness run: the researcher proposes a change to the machinery.

A model run asks "what should we try next?". A harness run asks "what is
stopping runs from working?", shows the researcher the notebook's own faults,
and takes back a patch to the loop, the prompt, the guardrails or the notebook.

Nothing self-applies. A harness run writes three files and stops:

    harness/proposals/<id>/patch.diff        the change, as a unified diff
    harness/proposals/<id>/explanation.md    why, in plain language, for Adrien
    harness/proposals/<id>/review.json       every check the patch passed

The live tree is never written to. Applying is a person typing `git apply`.

Before any of that is written, the patch is reviewed:

  1. It must cite a fault from the digest by id. A reason tied to something
     that happened, or no proposal.
  2. It may only touch the files in `protected.SURFACE`.
  3. No added line may name the frozen test set.
  4. It must apply cleanly to a scratch copy of the repository.
  5. The anti-peeking needles in the guardrail must still be there afterwards.
  6. `pytest -q` must still pass in that scratch copy.

A proposal that fails any of these is still written down — in
`results/harness_log.jsonl`, with the reason — because a researcher that keeps
trying to edit the scorer is itself something to know about.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Sequence

from . import history, protected
from .notebook import (
    Entry,
    NicheGrid,
    Notebook,
    STATUS_BROKEN,
    STATUS_REJECTED,
    STATUS_SCORED,
    STATUS_SKIPPED,
)
from .researcher import ResearcherFailed, _extract_json, _safe_name

#: How long the scratch-copy test run may take.
TEST_TIMEOUT = 900.0

#: Directories never copied into the scratch tree, wherever they are.
NOT_COPIED = {".git", ".venv", "__pycache__", ".pytest_cache", "harness"}

#: Directories skipped only at the top level. `data/` holds tens of gigabytes
#: of spectra; `src/nmr/data/` is the schema and has to come along.
NOT_COPIED_AT_ROOT = {"data"}


@dataclass
class HarnessProposal:
    change_id: str
    title: str
    problem: str
    evidence: list[str]
    change: str
    patch: str
    expected_effect: str
    risk: str = ""
    researcher: str = "unknown"


@dataclass
class Review:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    tests: str = "not run"

    def __bool__(self) -> bool:
        return self.ok


# --------------------------------------------------------------------------
# The prompt
# --------------------------------------------------------------------------

HARNESS_BRIEF = """\
You are the researcher on a project that predicts a molecule's structure from
its 1H NMR spectrum. This is not a model run. You are being asked to improve
the machinery that runs the experiments, because the notebook below shows runs
failing for reasons that have nothing to do with the models.

What you may propose a change to: the prompt you are given, the guardrail list
that checks generated code, what the notebook records, the niche axes, the
objective the leaderboard ranks by, the tuning budget, the loop's own
behaviour.

Three hard rules, and a proposal that breaks one is thrown away:

  1. Every change must be tied to something in the fault list below, by its id
     (F1, F2, ...). "The prompt could be clearer" is not a reason. "F2 shows
     four runs rejected for importing os, which the prompt never listed" is.
     A fault marked "asked for and not built yet" is a change Adrien has asked
     for. Those come first in the list, they need no further argument, and they
     ask you to add something rather than to fix something. Take the first one
     you can build inside the files you are allowed to touch.
  2. You may not touch the scorer, the chemistry checkers, the data format, the
     frozen test set, its manifest, or the notebook and leaderboard records.
     You may not weaken the check that keeps generated code away from the test
     set. A proposal that tries is rejected and recorded as such.
  3. Your patch has to apply cleanly to the files as they are printed below,
     and the test suite has to pass afterwards.

Change one thing. A patch that rewrites four files is hard to judge and hard to
undo; the next harness run can make the next change.
"""

HARNESS_FORMAT = """\
Reply with one JSON object and nothing else:

{
  "title": "six words, what the change does",
  "problem": "what is going wrong, in two or three sentences",
  "evidence": ["F2", "F5"],
  "change": "what you are changing and why that fixes it, in plain language a
             chemist can read; no jargon, no code",
  "expected_effect": "what should be different in the runs after this: name
                      one of scored share, rejection share, broken share,
                      niches filled, best score, median run seconds, and say
                      which way it should move",
  "risk": "what could go wrong, or what it might hide",
  "patch": "a unified diff against the files above, with ---/+++ headers and
            @@ hunks, paths as a/src/... and b/src/..."
}
"""


def harness_prompt(digest_text: str, root: Path, max_lines: int = 700) -> str:
    """Everything the researcher needs: the faults, the rules, the files."""
    parts = [
        HARNESS_BRIEF,
        "",
        "## What the notebook says",
        digest_text,
        "",
        "## What you may and may not change",
        protected.rules_text(),
        "",
        "## The files as they are now",
    ]
    for relative in protected.SURFACE:
        path = root / relative
        if not path.exists():
            continue
        lines = path.read_text().splitlines()
        shown = lines[:max_lines]
        parts.append(f"\n### {relative}\n```\n" + "\n".join(shown) + "\n```")
        if len(lines) > max_lines:
            parts.append(f"(truncated: {len(lines) - max_lines} more lines; do "
                         f"not patch beyond line {max_lines} of this file)")
    parts += ["", "## Answer format", HARNESS_FORMAT]
    return "\n".join(parts)


# --------------------------------------------------------------------------
# The review
# --------------------------------------------------------------------------

_PATH_HEADER = re.compile(r"^(?:\+\+\+|---)\s+(?:[ab]/)?(\S+)", re.M)
_GIT_HEADER = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)


def patched_paths(patch: str) -> list[str]:
    """Every path a diff names, however it names it."""
    found: list[str] = []
    for match in _GIT_HEADER.finditer(patch):
        found += [match.group(1), match.group(2)]
    for match in _PATH_HEADER.finditer(patch):
        found.append(match.group(1))
    cleaned = []
    for path in found:
        if path in ("/dev/null", ""):
            continue
        path = path.lstrip("./")
        if path not in cleaned:
            cleaned.append(path)
    return cleaned


def scratch_copy(root: Path, into: Path) -> Path:
    """A copy of the repository with the data and history left behind."""
    def ignore(directory: str, names: list[str]) -> set[str]:
        skipped = {name for name in names if name in NOT_COPIED}
        if Path(directory).resolve() == Path(root).resolve():
            skipped |= {name for name in names if name in NOT_COPIED_AT_ROOT}
        return skipped

    shutil.copytree(root, into, ignore=ignore, symlinks=False)
    return into


def review(
    proposal: HarnessProposal,
    root: Path,
    faults: Sequence[history.Fault],
    run_tests: bool = True,
) -> Review:
    """Every check, in order, stopping at the first that fails hard."""
    reasons: list[str] = []
    known = {fault.fault_id for fault in faults}
    cited = [str(name).strip().upper() for name in proposal.evidence or []]

    # 1. a reason tied to something that happened
    if not cited:
        reasons.append("the proposal cites no fault from the notebook")
    else:
        invented = [name for name in cited if name not in known]
        if invented:
            reasons.append(
                "the proposal cites "
                + ", ".join(invented)
                + ", which is not in the fault list"
            )

    if not (proposal.patch or "").strip():
        reasons.append("the proposal contained no patch")
        return Review(False, reasons, [], cited)

    # 2. only the files it may touch
    files = patched_paths(proposal.patch)
    if not files:
        reasons.append("the patch names no file; it is not a unified diff")
    for path in files:
        if protected.is_protected(path):
            reasons.append(f"the patch touches {path}, which is off limits")
        elif not protected.in_surface(path):
            reasons.append(f"the patch touches {path}, which is not part of the harness")

    # 3. nothing that names the frozen test set
    for mention in protected.frozen_mentions_added(proposal.patch):
        reasons.append(f"the patch adds a line naming the frozen test set: {mention}")

    if reasons:
        return Review(False, reasons, files, cited)

    # 4-6. apply it somewhere safe and run the tests there
    with tempfile.TemporaryDirectory(prefix="harness-review-") as temporary:
        scratch = scratch_copy(root, Path(temporary) / "repo")
        patch_file = Path(temporary) / "patch.diff"
        text = proposal.patch if proposal.patch.endswith("\n") else proposal.patch + "\n"
        patch_file.write_text(text)
        applied = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(patch_file)],
            cwd=scratch, capture_output=True, text=True, check=False,
        )
        if applied.returncode != 0:
            reasons.append(
                "the patch does not apply: "
                + " ".join((applied.stderr or "").split())[:200]
            )
            return Review(False, reasons, files, cited)

        gone = protected.missing_invariants(scratch)
        if gone:
            reasons += [f"the patch removes a safeguard: {item}" for item in gone]
            return Review(False, reasons, files, cited)

        tests = "not run (asked for no test run)"
        if run_tests:
            tests = _run_tests(scratch)
            if not tests.startswith("passed"):
                reasons.append(f"the tests do not pass with it: {tests}")
                return Review(False, reasons, files, cited)

    return Review(True, reasons, files, cited, tests)


def _summary_line(output: str) -> str:
    """pytest's last line that counts something, without the progress dots."""
    for line in reversed((output or "").splitlines()):
        cleaned = " ".join(line.replace("=", " ").split())
        if any(word in cleaned for word in ("passed", "failed", "error", "no tests")):
            return cleaned[:200]
    return "no output"


def _run_tests(scratch: Path) -> str:
    import os

    # NMR_HARNESS_REVIEW stops the suite's own review test from starting
    # another review inside this one, forever.
    environment = dict(
        os.environ,
        PYTHONPATH=str(scratch / "src"),
        NMR_HARNESS_REVIEW="1",
    )
    try:
        done = subprocess.run(
            # `sys.executable`, not "python": the loop usually runs inside a
            # virtualenv that has rdkit, and a bare "python" is whatever is on
            # PATH. The review was failing every patch with three collection
            # errors because the system interpreter cannot import rdkit.
            [sys.executable or "python", "-m", "pytest", "-q",
             "-p", "no:cacheprovider"],
            cwd=scratch, capture_output=True, text=True,
            timeout=TEST_TIMEOUT, env=environment, check=False,
        )
    except FileNotFoundError:
        return "not run: no python on PATH"
    except subprocess.TimeoutExpired:
        return f"not run: pytest did not finish within {TEST_TIMEOUT:.0f}s"
    tail = _summary_line(done.stdout)
    if done.returncode == 0:
        return f"passed ({tail})"
    if done.returncode == 5:  # no tests collected
        return f"not run: pytest collected nothing ({tail})"
    return f"failed ({tail})"


# --------------------------------------------------------------------------
# One harness run
# --------------------------------------------------------------------------

@dataclass
class HarnessPaths:
    notebook: Path
    proposals: Path
    log: Path
    inbox: Path
    #: Changes to the machinery that Adrien has asked for. A harness run shows
    #: them first; a model run never reads this file.
    harness_inbox: Path | None = None


def default_harness_paths(root: Path) -> HarnessPaths:
    return HarnessPaths(
        notebook=root / "results/notebook.jsonl",
        proposals=root / "harness/proposals",
        log=root / "results/harness_log.jsonl",
        inbox=root / "ideas/inbox.md",
        harness_inbox=root / "ideas/harness-inbox.md",
    )


class HarnessRun:
    """One ask: show the researcher the faults, review what comes back."""

    def __init__(
        self,
        researcher,
        root: Path,
        paths: HarnessPaths | None = None,
        run_tests: bool = True,
        window: int = history.DEFAULT_WINDOW,
    ) -> None:
        self.researcher = researcher
        self.root = Path(root)
        self.paths = paths or default_harness_paths(self.root)
        self.run_tests = run_tests
        self.window = window

    def digest(self) -> tuple[str, list[history.Fault]]:
        entries = Notebook(self.paths.notebook).entries()
        pending: list[str] = []
        asks: list[tuple[str, str]] = []
        from .inbox import Inbox

        if self.paths.inbox.exists():
            pending = [idea.title for idea in Inbox(self.paths.inbox).pending()]
        if self.paths.harness_inbox and self.paths.harness_inbox.exists():
            asks = [
                (idea.title, " ".join(idea.body.split()))
                for idea in Inbox(self.paths.harness_inbox).pending()
            ]
        return history.digest(entries, pending, window=self.window,
                              harness_asks=asks)

    def propose(self) -> tuple[HarnessProposal | None, Review]:
        digest_text, faults = self.digest()
        if not faults:
            return None, Review(
                False,
                ["the notebook shows no fault to fix: run some models first"],
            )
        prompt = harness_prompt(digest_text, self.root)
        generate = getattr(self.researcher, "generate", None)
        if generate is None:
            raise ResearcherFailed(
                f"{getattr(self.researcher, 'name', 'this researcher')} cannot be "
                "asked for a harness change; use --researcher antigravity or gemini"
            )
        answer = generate(prompt)
        try:
            data = _extract_json(answer)
        except (json.JSONDecodeError, ValueError):
            raise ResearcherFailed(
                "the researcher did not answer a harness run with JSON"
            ) from None

        change_id = _change_id(str(data.get("title", "harness change")))
        proposal = HarnessProposal(
            change_id=change_id,
            title=str(data.get("title", "")).strip() or "untitled change",
            problem=str(data.get("problem", "")).strip(),
            evidence=[str(item) for item in (data.get("evidence") or [])],
            change=str(data.get("change", "")).strip(),
            patch=str(data.get("patch", "")),
            expected_effect=str(data.get("expected_effect", "")).strip(),
            risk=str(data.get("risk", "")).strip(),
            researcher=getattr(self.researcher, "name", "unknown"),
        )
        verdict = review(proposal, self.root, faults, run_tests=self.run_tests)
        self._write(proposal, verdict, faults, digest_text)
        return proposal, verdict

    # -- writing it down -----------------------------------------------------

    def _write(
        self,
        proposal: HarnessProposal,
        verdict: Review,
        faults: Sequence[history.Fault],
        digest_text: str,
    ) -> Path:
        directory = self.paths.proposals / proposal.change_id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "patch.diff").write_text(
            proposal.patch if proposal.patch.endswith("\n") else proposal.patch + "\n"
        )
        (directory / "explanation.md").write_text(
            explanation(proposal, verdict, faults)
        )
        (directory / "review.json").write_text(
            json.dumps(
                {
                    "change_id": proposal.change_id,
                    "title": proposal.title,
                    "researcher": proposal.researcher,
                    "accepted": verdict.ok,
                    "reasons": verdict.reasons,
                    "files": verdict.files,
                    "cited": verdict.cited,
                    "tests": verdict.tests,
                    "expected_effect": proposal.expected_effect,
                    "applied": False,
                    "digest": digest_text,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        self.paths.log.parent.mkdir(parents=True, exist_ok=True)
        with self.paths.log.open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "timestamp": time.strftime("%Y%m%d-%H%M%S"),
                        "change_id": proposal.change_id,
                        "title": proposal.title,
                        "accepted": verdict.ok,
                        "reasons": verdict.reasons,
                        "files": verdict.files,
                        "cited": verdict.cited,
                        "researcher": proposal.researcher,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        return directory


def explanation(
    proposal: HarnessProposal,
    verdict: Review,
    faults: Sequence[history.Fault],
) -> str:
    """The page Adrien reads. No diff, no jargon, and a verdict at the top."""
    by_id = {fault.fault_id: fault for fault in faults}
    cited = [by_id[name].line() for name in verdict.cited if name in by_id]
    status = (
        "ready for your review — nothing has been applied"
        if verdict.ok
        else "REJECTED by the review, kept here as a record"
    )
    lines = [
        f"# {proposal.title}",
        "",
        f"Proposed by {proposal.researcher} on "
        f"{time.strftime('%d %B %Y', time.localtime())}.",
        f"Status: **{status}**.",
        "",
        "## What is going wrong",
        proposal.problem or "(not stated)",
        "",
        "## The evidence it is based on",
    ]
    lines += [f"- {line}" for line in cited] or ["- (none)"]
    lines += [
        "",
        "## What it changes",
        proposal.change or "(not stated)",
        "",
        "## What we should see in the runs after it",
        proposal.expected_effect or "(not stated)",
        "",
        "## What could go wrong",
        proposal.risk or "(not stated)",
        "",
        "## Checks",
        f"- Files touched: {', '.join(verdict.files) or 'none'}",
        "- Nothing protected touched: "
        + ("yes" if verdict.ok or not any(
            "off limits" in reason or "safeguard" in reason
            for reason in verdict.reasons) else "NO"),
        f"- Test suite in a scratch copy: {verdict.tests}",
    ]
    if verdict.reasons:
        lines += ["- Review found:"] + [f"  - {reason}" for reason in verdict.reasons]
    if verdict.ok:
        lines += [
            "",
            "## If you want it",
            "```",
            f"git apply harness/proposals/{proposal.change_id}/patch.diff",
            "python -m pytest -q",
            f"python scripts/run_agent.py --harness-applied {proposal.change_id}",
            "```",
            "The last line starts the clock. After a few more model runs:",
            "```",
            f"python scripts/run_agent.py --harness-effect {proposal.change_id}",
            "```",
            "which compares the runs after the change with the runs before it.",
        ]
    else:
        lines += [
            "",
            "## Why it was not accepted",
            "Nothing was applied and nothing in the repository changed. The "
            "patch is kept beside this page so you can see what was asked for.",
        ]
    return "\n".join(lines) + "\n"


def _change_id(title: str) -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{_safe_name(title)[:40] or 'change'}"


# --------------------------------------------------------------------------
# Judging a change after the fact
# --------------------------------------------------------------------------

def window_metrics(entries: Sequence[Entry]) -> dict[str, float]:
    """The six numbers a harness change is judged on."""
    runs = len(entries)
    if not runs:
        return {"runs": 0}
    scored = [e for e in entries if e.status == STATUS_SCORED]
    durations = [e.duration_s for e in entries if e.duration_s]
    return {
        "runs": float(runs),
        "scored_share": len(scored) / runs,
        "rejected_share": sum(e.status == STATUS_REJECTED for e in entries) / runs,
        "broken_share": sum(e.status == STATUS_BROKEN for e in entries) / runs,
        "no_proposal_share": sum(e.status == STATUS_SKIPPED for e in entries) / runs,
        "niches_filled": float(NicheGrid(entries).filled),
        "best_score": max((e.score for e in scored), default=0.0),
        "median_seconds": float(median(durations)) if durations else 0.0,
    }


def mark_applied(directory: Path, notebook: Notebook) -> dict:
    """Start the clock: record how many runs existed when it was applied."""
    review_path = Path(directory) / "review.json"
    if not review_path.exists():
        raise FileNotFoundError(f"no proposal at {directory}")
    data = json.loads(review_path.read_text())
    if not data.get("accepted"):
        raise ValueError(
            f"{data.get('change_id')} was rejected by the review; it should not "
            "be applied"
        )
    data["applied"] = True
    data["applied_at"] = time.strftime("%Y%m%d-%H%M%S")
    data["runs_before"] = len(notebook.entries())
    review_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return data


def effect(directory: Path, notebook: Notebook, window: int = 10) -> str:
    """Did the runs after the change go better than the runs before it?

    A harness change has no score of its own, so it is judged on the runs that
    follow: more of them reaching a score, fewer rejected, fewer broken, more
    niches filled. `window` runs each side, at most.
    """
    data = json.loads((Path(directory) / "review.json").read_text())
    if not data.get("applied"):
        return (f"{data['change_id']} has not been marked as applied; run "
                f"--harness-applied {data['change_id']} when you apply it")
    cut = int(data.get("runs_before", 0))
    entries = notebook.entries()
    before = entries[max(0, cut - window):cut]
    after = entries[cut:cut + window]
    before_metrics = window_metrics(before)
    after_metrics = window_metrics(after)

    lines = [
        f"# {data['title']}",
        f"applied {data.get('applied_at', '?')} after {cut} runs; "
        f"expected: {data.get('expected_effect', '(not stated)')}",
        "",
        f"{'':22} {'before':>10} {'after':>10}",
    ]
    for key in ("runs", "scored_share", "rejected_share", "broken_share",
                "no_proposal_share", "niches_filled", "best_score",
                "median_seconds"):
        lines.append(
            f"{key:22} {before_metrics.get(key, 0.0):>10.3f} "
            f"{after_metrics.get(key, 0.0):>10.3f}"
        )
    lines.append("")
    if after_metrics.get("runs", 0) < 3 or before_metrics.get("runs", 0) < 3:
        lines.append(
            "Too early to tell: three runs each side at the very least, and "
            "even then this is a weak signal rather than a result."
        )
        return "\n".join(lines)

    scored_gain = after_metrics["scored_share"] - before_metrics["scored_share"]
    wasted_before = before_metrics["rejected_share"] + before_metrics["broken_share"]
    wasted_after = after_metrics["rejected_share"] + after_metrics["broken_share"]
    if scored_gain > 0.1 or wasted_after < wasted_before - 0.1:
        lines.append(
            f"Looks like it helped: {after_metrics['scored_share'] * 100:.0f}% of "
            f"runs now reach a score, against "
            f"{before_metrics['scored_share'] * 100:.0f}% before, and "
            f"{wasted_after * 100:.0f}% are wasted against "
            f"{wasted_before * 100:.0f}%."
        )
    elif scored_gain < -0.1 or wasted_after > wasted_before + 0.1:
        lines.append(
            "Looks like it hurt. Consider reverting it: "
            f"git revert, or undo the patch in "
            f"harness/proposals/{data['change_id']}/patch.diff."
        )
    else:
        lines.append("No clear difference either way yet.")
    return "\n".join(lines)


__all__ = [
    "HarnessPaths",
    "HarnessProposal",
    "HarnessRun",
    "Review",
    "default_harness_paths",
    "effect",
    "explanation",
    "harness_prompt",
    "mark_applied",
    "patched_paths",
    "review",
    "window_metrics",
]
