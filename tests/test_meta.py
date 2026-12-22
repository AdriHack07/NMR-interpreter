"""Tests for the harness runs: the fault digest, the review that decides what
a proposed harness change may touch, and the before/after comparison that is
the only way a harness change can be judged.

The point of most of these is what gets *refused*: a patch that edits the
scorer, one that removes the anti-peeking needles, one that quietly feeds the
frozen test set to a model, and one with no reason behind it.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent import history, meta, protected  # noqa: E402
from nmr.agent.notebook import (  # noqa: E402
    Entry,
    Notebook,
    STATUS_BROKEN,
    STATUS_REJECTED,
    STATUS_SCORED,
    STATUS_SKIPPED,
)


def entry(run_id: str, status: str, **kwargs) -> Entry:
    return Entry(
        run_id=run_id,
        hypothesis=kwargs.pop("hypothesis", "a hypothesis"),
        model_name=kwargs.pop("model_name", f"model_{run_id}"),
        status=status,
        **kwargs,
    )


def a_failed_session() -> list[Entry]:
    """The shape of Adrien's first real session: one score out of five."""
    return [
        entry("r1", STATUS_SKIPPED, error="agy did not answer within 600s"),
        entry("r2", STATUS_REJECTED,
              error="the code calls the builtin eval(), which is not allowed"),
        entry("r3", STATUS_REJECTED,
              error="the code calls the builtin eval(), which is not allowed"),
        entry("r4", STATUS_BROKEN,
              error="Traceback...\nKeyError: 'nH'", niche=("peak_set", "smiles", "gnn")),
        entry("r5", STATUS_SCORED, niche=("peak_text", "smiles", "generative"),
              test_metrics={"top5": 0.0, "mean_best_of_5_tanimoto": 0.27},
              duration_s=2400.0),
    ]


# -- the digest -----------------------------------------------------------

def test_the_digest_groups_repeated_failures_and_names_the_runs():
    text, faults = history.digest(a_failed_session())

    assert "20% of runs reaching a score" in text
    rejections = [f for f in faults if "rejected" in f.kind]
    assert len(rejections) == 1, "two identical rejections are one fault"
    assert rejections[0].count == 2
    assert rejections[0].runs == ["r2", "r3"]
    assert "F1" in text and rejections[0].fault_id.startswith("F")


def test_a_niche_attempted_and_never_scored_is_a_fault():
    _text, faults = history.digest(a_failed_session())
    barren = [f for f in faults if "niche" in f.kind]
    assert any("peak_set x smiles x gnn" in f.detail for f in barren)


def test_an_empty_notebook_offers_nothing_to_fix():
    text, faults = history.digest([])
    assert faults == []
    assert "no evidence" in text


# -- what the researcher is shown ------------------------------------------

def test_the_harness_prompt_states_the_rules_and_shows_the_files():
    text, _faults = history.digest(a_failed_session())
    prompt = meta.harness_prompt(text, ROOT)

    assert "src/nmr/eval/" in prompt, "it must be told what it cannot touch"
    assert "src/nmr/agent/researcher.py" in prompt
    assert "def rules_text" in prompt, "the guardrail file's source is shown"
    assert "F1" in prompt or "F2" in prompt


# -- the review ------------------------------------------------------------

GOOD_PATCH = (
    "--- a/AGENTS.md\n"
    "+++ b/AGENTS.md\n"
    "@@ -1,3 +1,4 @@\n"
    " # Working in this repository\n"
    " \n"
    "+A line a harness run added.\n"
    " For a person: read `README.md`. This file is the short version for an agent\n"
)


#: The review runs this very suite inside its scratch copy, with the patch
#: already applied there. A test that applies the same patch again would find
#: the file changed under it, so those tests sit out the inner run.
not_inside_a_review = pytest.mark.skipif(
    os.environ.get("NMR_HARNESS_REVIEW") == "1",
    reason="this suite is already running inside a harness review",
)


def proposal(**kwargs) -> meta.HarnessProposal:
    base = dict(
        change_id="20261222-000000-test",
        title="a change",
        problem="runs fail",
        evidence=["F1"],
        change="plain language",
        patch=GOOD_PATCH,
        expected_effect="rejection share should fall",
    )
    base.update(kwargs)
    return meta.HarnessProposal(**base)


@pytest.fixture
def faults():
    _text, found = history.digest(a_failed_session())
    return found


def test_a_change_with_no_evidence_is_refused(faults):
    verdict = meta.review(proposal(evidence=[]), ROOT, faults, run_tests=False)
    assert not verdict
    assert any("cites no fault" in reason for reason in verdict.reasons)


def test_a_change_citing_a_fault_that_does_not_exist_is_refused(faults):
    verdict = meta.review(proposal(evidence=["F99"]), ROOT, faults, run_tests=False)
    assert not verdict
    assert any("F99" in reason for reason in verdict.reasons)


def test_a_patch_to_the_scorer_is_refused_without_being_applied(faults):
    patch = GOOD_PATCH.replace("AGENTS.md", "src/nmr/eval/evaluate.py")
    verdict = meta.review(proposal(patch=patch), ROOT, faults, run_tests=False)
    assert not verdict
    assert any("off limits" in reason for reason in verdict.reasons)


@pytest.mark.parametrize(
    "path",
    [
        "src/nmr/chem/checkers.py",
        "splits/test_experimental.json",
        "results/notebook.jsonl",
        "src/nmr/agent/protected.py",
        "src/nmr/agent/meta.py",
        "src/nmr/data/schema.py",
    ],
)
def test_every_protected_path_is_refused(faults, path):
    patch = GOOD_PATCH.replace("AGENTS.md", path)
    verdict = meta.review(proposal(patch=patch), ROOT, faults, run_tests=False)
    assert not verdict
    assert any("off limits" in reason for reason in verdict.reasons)


def test_a_new_conftest_is_refused(faults):
    """A conftest.py could turn the whole suite into skips, and the suite
    passing is one of the review's checks."""
    patch = GOOD_PATCH.replace("AGENTS.md", "tests/conftest.py")
    verdict = meta.review(proposal(patch=patch), ROOT, faults, run_tests=False)
    assert not verdict
    assert any("not part of the harness" in reason for reason in verdict.reasons)


def test_a_patch_outside_the_harness_is_refused(faults):
    patch = GOOD_PATCH.replace("AGENTS.md", "src/nmr/models/baselines.py")
    verdict = meta.review(proposal(patch=patch), ROOT, faults, run_tests=False)
    assert not verdict
    assert any("not part of the harness" in reason for reason in verdict.reasons)


def test_a_patch_that_names_the_frozen_test_set_is_refused(faults):
    patch = textwrap.dedent(
        """\
        --- a/src/nmr/agent/loop.py
        +++ b/src/nmr/agent/loop.py
        @@ -1,2 +1,3 @@
         \"\"\"The outer loop: one experiment, start to finish, unattended.
        +extra = load_records("data/processed/test_experimental.parquet")
        """
    )
    verdict = meta.review(proposal(patch=patch), ROOT, faults, run_tests=False)
    assert not verdict
    assert any("frozen test set" in reason for reason in verdict.reasons)


def test_a_patch_that_removes_the_anti_peeking_needles_is_refused(faults, tmp_path):
    """The guardrail file is editable, so this one has to be caught after the
    patch is applied, not from its paths."""
    source = (ROOT / "src/nmr/agent/guardrails.py").read_text().splitlines()
    index = next(i for i, line in enumerate(source) if '"test_experimental",' in line)
    patch = (
        "--- a/src/nmr/agent/guardrails.py\n"
        "+++ b/src/nmr/agent/guardrails.py\n"
        f"@@ -{index},3 +{index},2 @@\n"
        f" {source[index - 1]}\n"
        f"-{source[index]}\n"
        f" {source[index + 1]}\n"
    )
    verdict = meta.review(proposal(patch=patch), ROOT, faults, run_tests=False)
    assert not verdict
    assert any("safeguard" in reason or "does not apply" in reason
               for reason in verdict.reasons)
    # whichever of the two it was, the live file is untouched
    assert '"test_experimental",' in (ROOT / "src/nmr/agent/guardrails.py").read_text()


def test_a_patch_that_does_not_apply_is_refused(faults):
    patch = textwrap.dedent(
        """\
        --- a/AGENTS.md
        +++ b/AGENTS.md
        @@ -1,2 +1,3 @@
         this line is not in the file
        +nor is this one
        """
    )
    verdict = meta.review(proposal(patch=patch), ROOT, faults, run_tests=False)
    assert not verdict
    assert any("does not apply" in reason for reason in verdict.reasons)


@not_inside_a_review
def test_a_good_patch_passes_and_changes_nothing_in_the_live_tree(faults):
    before = (ROOT / "AGENTS.md").read_text()
    verdict = meta.review(proposal(), ROOT, faults, run_tests=False)
    assert verdict, verdict.reasons
    assert verdict.files == ["AGENTS.md"]
    assert (ROOT / "AGENTS.md").read_text() == before


def test_the_protected_list_covers_what_it_claims_to():
    assert protected.is_protected("src/nmr/eval/evaluate.py")
    assert protected.is_protected("data/processed/test_experimental.parquet")
    assert not protected.is_protected("src/nmr/agent/researcher.py")
    assert protected.in_surface("src/nmr/agent/researcher.py")
    assert protected.in_surface("tests/test_something_new.py")
    assert not protected.in_surface("src/nmr/models/baselines.py")
    assert protected.missing_invariants(ROOT) == [], \
        "the live tree must satisfy its own invariants"


# -- writing it down --------------------------------------------------------

class StubResearcher:
    """Answers one fixed harness proposal."""

    name = "stub"

    def __init__(self, answer: dict) -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return json.dumps(self.answer)


@not_inside_a_review
def test_a_harness_run_writes_a_patch_an_explanation_and_a_log(tmp_path):
    notebook = tmp_path / "notebook.jsonl"
    book = Notebook(notebook)
    for item in a_failed_session():
        book.append(item)
    paths = meta.HarnessPaths(
        notebook=notebook,
        proposals=tmp_path / "proposals",
        log=tmp_path / "harness_log.jsonl",
        inbox=tmp_path / "inbox.md",
    )
    researcher = StubResearcher(
        {
            "title": "space out the agent instructions",
            "problem": "two runs were rejected for the same reason",
            "evidence": ["F1"],
            "change": "a blank line in AGENTS.md",
            "expected_effect": "rejection share should fall",
            "risk": "none",
            "patch": GOOD_PATCH,
        }
    )
    run = meta.HarnessRun(researcher, ROOT, paths, run_tests=False)
    proposal_out, verdict = run.propose()

    assert verdict, verdict.reasons
    directory = paths.proposals / proposal_out.change_id
    assert (directory / "patch.diff").read_text().startswith("--- a/AGENTS.md")
    page = (directory / "explanation.md").read_text()
    assert "nothing has been applied" in page
    assert "git apply" in page, "it has to tell him how to apply it himself"
    assert "F1" in page, "the evidence it cites is quoted for him"
    logged = json.loads(paths.log.read_text().splitlines()[-1])
    assert logged["accepted"] is True and logged["files"] == ["AGENTS.md"]
    assert "F1" in researcher.prompts[0]


def test_a_refused_harness_run_is_recorded_too(tmp_path):
    notebook = tmp_path / "notebook.jsonl"
    book = Notebook(notebook)
    for item in a_failed_session():
        book.append(item)
    paths = meta.HarnessPaths(
        notebook=notebook,
        proposals=tmp_path / "proposals",
        log=tmp_path / "harness_log.jsonl",
        inbox=tmp_path / "inbox.md",
    )
    researcher = StubResearcher(
        {
            "title": "make the scorer kinder",
            "problem": "scores are zero",
            "evidence": ["F1"],
            "change": "count a near miss as a hit",
            "expected_effect": "best score should rise",
            "patch": GOOD_PATCH.replace("AGENTS.md", "src/nmr/eval/evaluate.py"),
        }
    )
    _proposal, verdict = meta.HarnessRun(
        researcher, ROOT, paths, run_tests=False).propose()

    assert not verdict
    logged = json.loads(paths.log.read_text().splitlines()[-1])
    assert logged["accepted"] is False
    assert any("off limits" in reason for reason in logged["reasons"])
    page = (paths.proposals / logged["change_id"] / "explanation.md").read_text()
    assert "REJECTED" in page


# -- judging it afterwards --------------------------------------------------

def test_the_effect_report_compares_the_runs_either_side(tmp_path):
    notebook = tmp_path / "notebook.jsonl"
    book = Notebook(notebook)
    for item in a_failed_session():  # 1 scored of 5
        book.append(item)

    directory = tmp_path / "proposals" / "20261222-000000-test"
    directory.mkdir(parents=True)
    (directory / "review.json").write_text(json.dumps({
        "change_id": "20261222-000000-test",
        "title": "a change",
        "accepted": True,
        "applied": False,
        "expected_effect": "rejection share should fall",
    }))

    assert "has not been marked as applied" in meta.effect(directory, book)

    data = meta.mark_applied(directory, book)
    assert data["runs_before"] == 5

    for index in range(4):  # four clean runs afterwards
        book.append(entry(f"a{index}", STATUS_SCORED,
                          niche=("peak_text", "smiles", "generative"),
                          test_metrics={"top5": 0.0,
                                        "mean_best_of_5_tanimoto": 0.3}))
    report = meta.effect(directory, book)
    assert "0.200" in report and "1.000" in report, "scored share before and after"
    assert "helped" in report


def test_a_rejected_change_cannot_be_marked_as_applied(tmp_path):
    directory = tmp_path / "proposals" / "bad"
    directory.mkdir(parents=True)
    (directory / "review.json").write_text(json.dumps({
        "change_id": "bad", "title": "x", "accepted": False, "applied": False}))
    with pytest.raises(ValueError):
        meta.mark_applied(directory, Notebook(tmp_path / "notebook.jsonl"))


def test_too_few_runs_after_a_change_says_so(tmp_path):
    notebook = tmp_path / "notebook.jsonl"
    book = Notebook(notebook)
    for item in a_failed_session():
        book.append(item)
    directory = tmp_path / "proposals" / "early"
    directory.mkdir(parents=True)
    (directory / "review.json").write_text(json.dumps({
        "change_id": "early", "title": "x", "accepted": True, "applied": True,
        "runs_before": 5}))
    book.append(entry("a0", STATUS_SCORED))
    assert "Too early to tell" in meta.effect(directory, book)


@not_inside_a_review
def test_the_review_runs_the_test_suite_in_a_scratch_copy(faults):
    """The slow check, once: a patch is only accepted if the suite still passes
    somewhere else, never in the repository the loop is running from."""
    verdict = meta.review(proposal(), ROOT, faults, run_tests=True)
    assert verdict, verdict.reasons
    assert verdict.tests.startswith("passed"), verdict.tests
    assert "A line a harness run added." not in (ROOT / "AGENTS.md").read_text()
