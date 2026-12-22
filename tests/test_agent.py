"""Tests for the research loop: the inbox, the guardrails, the notebook, the
inner tuning loop, and one full run with a stand-in researcher.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent import guardrails  # noqa: E402
from nmr.agent.inbox import Inbox, write_report  # noqa: E402
from nmr.agent.loop import (  # noqa: E402
    NO_PROPOSAL_PREFIX,
    LoopConfig,
    LoopPaths,
    ResearchLoop,
)
from nmr.agent.notebook import (  # noqa: E402
    Entry,
    NicheGrid,
    Notebook,
    STATUS_SCORED,
)
from nmr.agent.researcher import (  # noqa: E402
    Context,
    Proposal,
    ResearcherFailed,
    ScriptedResearcher,
    _extract_json,
    build_researcher,
)
from nmr.agent.tuning import tune  # noqa: E402
from nmr.data.schema import Peak, Record, Spectrum, records_to_frame  # noqa: E402

@pytest.fixture(autouse=True)
def clean_experiments():
    """Remove any model a test wrote, even when the test fails."""
    from nmr.registry import experiments_dir

    before = set(experiments_dir().glob("*.py")) if experiments_dir().exists() else set()
    yield
    if experiments_dir().exists():
        for path in set(experiments_dir().glob("*.py")) - before:
            path.unlink()


GOOD_MODULE = textwrap.dedent(
    '''\
    """A model that always answers ethanol."""

    from nmr.models.base import BaseModel, Candidate, normalise
    from nmr.registry import register_model


    @register_model("always_ethanol")
    class AlwaysEthanol(BaseModel):
        input_representation = "peak_text"
        output_representation = "smiles"
        family = "rules"

        SEARCH_SPACE = {"confidence": ("float", 0.1, 0.9)}

        def __init__(self, confidence: float = 0.5):
            self.confidence = confidence

        def fit(self, records):
            return self

        def predict(self, spectrum, top_k=5):
            return normalise([Candidate("CCO", self.confidence)], top_k)
    '''
)


# --- guardrails -------------------------------------------------------------

def test_guardrails_accept_a_well_formed_model():
    assert guardrails.check(GOOD_MODULE)


def test_guardrails_reject_reading_the_frozen_test_set():
    verdict = guardrails.check(
        GOOD_MODULE.replace(
            "return self",
            "import pandas; pandas.read_parquet('data/processed/test_experimental.parquet'); return self",
        )
    )
    assert not verdict
    assert "frozen test set" in verdict.reason


def test_guardrails_reject_shelling_out():
    verdict = guardrails.check(GOOD_MODULE.replace(
        "from nmr.registry import register_model",
        "import subprocess\nfrom nmr.registry import register_model",
    ))
    assert not verdict
    assert "subprocess" in verdict.reason


def test_guardrails_reject_eval_and_open():
    assert not guardrails.check(GOOD_MODULE.replace("return self", "eval('1'); return self"))
    assert not guardrails.check(
        GOOD_MODULE.replace("return self", "open('x', 'w'); return self")
    )


def test_guardrails_allow_ordinary_torch_and_re_calls():
    """model.eval(), torch.compile() and re.compile() are not the builtins
    eval() and compile(); three proposals were thrown away over this."""
    source = GOOD_MODULE.replace(
        "        def fit(self, records):\n            return self",
        textwrap.dedent(
            """\
                    def fit(self, records):
                        import re
                        import torch

                        pattern = re.compile(r"[A-Z]")
                        module = torch.nn.Linear(2, 2)
                        module.eval()
                        compiled = torch.compile(module)
                        value = getattr(self, "confidence", 0.5)
                        return self
            """
        ).rstrip("\n"),
    )
    verdict = guardrails.check(source)
    assert verdict, verdict.reason


def test_guardrails_still_reject_the_builtins_that_matter():
    for call in ("eval('1')", "exec('x=1')", "open('x', 'w')", "__import__('os')"):
        source = GOOD_MODULE.replace("return self", f"{call}; return self", 1)
        verdict = guardrails.check(source)
        assert not verdict, call
        assert "builtin" in verdict.reason


def test_guardrails_say_each_problem_once():
    source = GOOD_MODULE.replace(
        "return self", "eval('1'); eval('2'); eval('3'); return self", 1
    )
    verdict = guardrails.check(source)
    assert len(verdict.reasons) == 1


def test_the_prompt_states_the_rules_the_check_enforces():
    rules = guardrails.rules_text()
    for name in guardrails.FORBIDDEN_CALLS:
        assert f"{name}()" in rules
    assert "numpy" in rules and "rdkit" in rules
    assert "register_model" in rules


def test_guardrails_reject_code_with_no_model():
    assert not guardrails.check("x = 1\n")


def test_guardrails_reject_code_that_does_not_parse():
    verdict = guardrails.check("def broken(:\n")
    assert not verdict
    assert "does not parse" in verdict.reason


# --- inbox ------------------------------------------------------------------

INBOX = textwrap.dedent(
    """\
    # Idea inbox

    Some preamble.

    ## [ ] First idea

    Body of the first idea.

    ## [x] Already tried

    Body of a finished idea.

    ## [ ] Second idea

    Body of the second.
    """
)


def test_inbox_reads_ideas_and_their_boxes(tmp_path):
    path = tmp_path / "inbox.md"
    path.write_text(INBOX)
    inbox = Inbox(path)
    ideas = inbox.ideas()
    assert [i.title for i in ideas] == ["First idea", "Already tried", "Second idea"]
    assert [i.done for i in ideas] == [False, True, False]
    assert "Body of the first" in ideas[0].body


def test_the_oldest_pending_idea_comes_first(tmp_path):
    path = tmp_path / "inbox.md"
    path.write_text(INBOX)
    assert Inbox(path).next_idea().title == "First idea"


def test_marking_an_idea_done_ticks_the_box_and_notes_the_outcome(tmp_path):
    path = tmp_path / "inbox.md"
    path.write_text(INBOX)
    inbox = Inbox(path)
    idea = inbox.next_idea()
    inbox.mark_done(idea, "top-5 12.0%")
    text = path.read_text()
    assert "## [x] First idea" in text
    assert "_Tried: top-5 12.0%_" in text
    assert Inbox(path).next_idea().title == "Second idea"


def test_report_is_written_in_plain_language(tmp_path):
    path = tmp_path / "inbox.md"
    path.write_text(INBOX)
    idea = Inbox(path).next_idea()
    entry = Entry(
        run_id="r", hypothesis="try something", model_name="m",
        status=STATUS_SCORED, niche=("peak_text", "smiles", "rules"),
        test_metrics={"top1": 0.02, "top5": 0.08, "mean_best_of_5_tanimoto": 0.42},
    )
    report = write_report(tmp_path / "reports", idea, entry)
    text = report.read_text()
    assert "First idea" in text
    assert "8.0%" in text and "2.0%" in text
    assert "similarity" in text
    assert "top5" not in text  # no jargon in the body


def test_report_explains_a_run_that_never_scored(tmp_path):
    entry = Entry(run_id="r", hypothesis="try something", model_name="m",
                  status="broken", error="it raised ValueError")
    text = write_report(tmp_path / "reports", None, entry).read_text()
    assert "did not get as far as a score" in text
    assert "Nothing is wrong with the idea itself" in text


# --- notebook and niche grid ---------------------------------------------------

def make_entry(name: str, niche, top5: float, status: str = STATUS_SCORED) -> Entry:
    return Entry(
        run_id=name, hypothesis="h", model_name=name, status=status, niche=niche,
        test_metrics={"top5": top5, "mean_best_of_5_tanimoto": 0.2},
    )


def test_notebook_round_trips_entries(tmp_path):
    notebook = Notebook(tmp_path / "notebook.jsonl")
    notebook.append(make_entry("a", ("peak_text", "smiles", "rules"), 0.1))
    notebook.append(make_entry("b", ("peak_set", "selfies", "gnn"), 0.0, "broken"))
    entries = notebook.entries()
    assert [e.model_name for e in entries] == ["a", "b"]
    assert entries[0].niche == ("peak_text", "smiles", "rules")
    assert [e.model_name for e in notebook.scored()] == ["a"]
    assert notebook.tried_model_names() == {"a", "b"}


def test_the_grid_keeps_the_best_model_per_niche():
    grid = NicheGrid([
        make_entry("a", ("peak_text", "smiles", "rules"), 0.1),
        make_entry("b", ("peak_text", "smiles", "rules"), 0.3),
        make_entry("c", ("peak_set", "selfies", "gnn"), 0.2),
    ])
    assert grid.filled == 2
    assert grid.best_by_niche[("peak_text", "smiles", "rules")].model_name == "b"
    assert grid.weakest(1)[0][0] == ("peak_set", "selfies", "gnn")


def test_the_grid_asks_for_exploration_every_fifth_run():
    """Counted over the notebook, not over one invocation of the CLI.

    `should_explore` used to take the run index inside the current `--runs`
    batch, so the default `--runs 1` left it at 0 for ever and the loop never
    explored at all.
    """
    grid = NicheGrid([], explore_every=5)
    assert not grid.should_explore(0)
    assert not grid.should_explore(3)
    assert grid.should_explore(4)  # the fifth run of the project

    four_already_done = NicheGrid(
        [make_entry(f"m{i}", ("peak_text", "smiles", "rules"), 0.0)
         for i in range(4)],
        explore_every=5,
    )
    # A fresh `--runs 1` invocation, but the fifth run of the project.
    assert four_already_done.should_explore(0)


def test_untried_combinations_exclude_what_has_been_attempted():
    grid = NicheGrid([make_entry("a", ("peak_text", "smiles", "rules"), 0.0, "broken")])
    untried = grid.untried_combinations(["peak_text"], ["smiles"], ["rules", "gnn"])
    assert untried == [("peak_text", "smiles", "gnn")]


# --- researcher ----------------------------------------------------------------

def test_json_is_extracted_from_a_fenced_block():
    data = _extract_json('```json\n{"hypothesis": "x", "code": "y"}\n```')
    assert data["hypothesis"] == "x"


def test_json_is_extracted_from_surrounding_chatter():
    data = _extract_json('Sure! {"hypothesis": "x"} hope that helps')
    assert data["hypothesis"] == "x"


def test_the_scripted_researcher_serves_the_seed_bank():
    researcher = ScriptedResearcher()
    assert researcher.available(), "the seed bank is empty"
    proposal = researcher.propose(_context())
    assert proposal.code
    assert guardrails.check(proposal.code), guardrails.check(proposal.code).reason


def test_the_scripted_researcher_does_not_consume_ideas():
    assert ScriptedResearcher().consumes_ideas is False


def test_the_scripted_researcher_skips_models_already_tried():
    researcher = ScriptedResearcher()
    first = researcher.propose(_context()).model_name
    second = researcher.propose(_context(used=[first])).model_name
    assert first != second


def test_build_researcher_falls_back_when_there_is_no_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(
        "nmr.agent.researcher.AntigravityResearcher.check_login",
        lambda self: False,
    )
    assert isinstance(build_researcher("auto"), ScriptedResearcher)


def test_gemini_needs_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="no Gemini API key"):
        build_researcher("gemini")


def _context(used: list[str] | None = None) -> Context:
    return Context(
        leaderboard="nothing yet", niches="none", recent="none", idea=None,
        explore=False, inputs=["peak_text"], outputs=["smiles"],
        already_used_names=used or [],
    )


# --- inner tuning loop ------------------------------------------------------------

def test_tuning_searches_the_declared_space():
    from nmr.models.baselines import PeakRetrievalModel

    records = [_record("CCO", [3.7, 1.2]), _record("Cc1ccccc1", [7.2, 2.3])]
    result = tune(
        PeakRetrievalModel, records, records,
        {"n_bins": ("categorical", [160, 320]), "smoothing": ("categorical", [0, 1])},
        trials=2,
    )
    assert result.trials == 2
    assert set(result.best_params) == {"n_bins", "smoothing"}
    assert result.best_value > 0  # the answers are in the bank, so it should score


def test_tuning_without_a_space_just_scores_the_defaults():
    from nmr.models.baselines import FormulaPriorModel

    records = [_record("CCO", [3.7])]
    result = tune(FormulaPriorModel, records, records, None)
    assert result.searcher == "none"
    assert result.best_params == {}


# --- the loop, end to end ------------------------------------------------------

class StubResearcher:
    """Stands in for Gemini: returns a fixed module."""

    name = "stub"

    def __init__(self, code: str = GOOD_MODULE, name: str = "always_ethanol"):
        self.code = code
        self.model_name = name
        self.seen: list[Context] = []

    def propose(self, context: Context) -> Proposal:
        self.seen.append(context)
        return Proposal(
            hypothesis="ethanol is always the answer",
            model_name=self.model_name,
            code=self.code,
            niche=("peak_text", "smiles", "rules"),
            researcher=self.name,
        )


def _record(smiles: str, shifts: list[float]) -> Record:
    from nmr.chem.checkers import molecular_formula

    return Record(
        record_id=smiles, source="test", smiles=smiles, simulated=False,
        spectrum=Spectrum(
            peaks=tuple(Peak(shift=s, n_h=1, multiplicity="s") for s in shifts),
            molecular_formula=molecular_formula(smiles),
        ),
    )


def _paths(tmp_path: Path) -> LoopPaths:
    records = [_record("CCO", [3.7, 1.2]), _record("Cc1ccccc1", [7.2, 2.3])]
    frame = records_to_frame(records)
    (tmp_path / "data").mkdir()
    for name in ("train", "val", "test"):
        frame.to_parquet(tmp_path / f"data/{name}.parquet", index=False)
    return LoopPaths(
        train=tmp_path / "data/train.parquet",
        validation=tmp_path / "data/val.parquet",
        test=tmp_path / "data/test.parquet",
        notebook=tmp_path / "results/notebook.jsonl",
        leaderboard=tmp_path / "results/leaderboard.jsonl",
        inbox=tmp_path / "inbox.md",
        reports=tmp_path / "reports",
    )


def test_one_run_writes_a_model_scores_it_and_logs_it(tmp_path):
    paths = _paths(tmp_path)
    paths.inbox.write_text(INBOX)
    loop = ResearchLoop(StubResearcher(), paths, LoopConfig(runs=1, trials=2))
    entry = loop.run_once(0)

    assert entry.status == STATUS_SCORED
    assert entry.idea_source == "user"
    assert entry.idea_id == "first-idea"
    assert entry.hyperparameters  # the inner loop ran
    assert entry.test_metrics["valid_smiles"] == 1.0
    # ethanol is one of the two test molecules
    assert entry.test_metrics["top5"] == pytest.approx(0.5)

    assert Notebook(paths.notebook).entries()[0].model_name == "always_ethanol"
    assert json.loads(paths.leaderboard.read_text().splitlines()[0])["name"] == (
        "always_ethanol"
    )
    assert "## [x] First idea" in paths.inbox.read_text()
    assert list(paths.reports.glob("*.md"))

    assert (ROOT / "src/nmr/models/experiments/always_ethanol.py").exists()


def test_a_rejected_proposal_is_logged_and_never_imported(tmp_path):
    paths = _paths(tmp_path)
    bad = GOOD_MODULE.replace(
        "from nmr.registry import register_model",
        "import socket\nfrom nmr.registry import register_model",
    )
    loop = ResearchLoop(StubResearcher(bad, "bad_model"), paths, LoopConfig(runs=1))
    entry = loop.run_once(0)
    assert entry.status == "rejected"
    assert "socket" in entry.error
    assert not (ROOT / "src/nmr/models/experiments/bad_model.py").exists()


def test_a_model_that_crashes_is_logged_as_broken(tmp_path):
    paths = _paths(tmp_path)
    crashing = GOOD_MODULE.replace(
        "return normalise([Candidate(\"CCO\", self.confidence)], top_k)",
        "raise ValueError('no idea')",
    ).replace("always_ethanol", "crashing_model").replace(
        "AlwaysEthanol", "CrashingModel"
    )
    loop = ResearchLoop(StubResearcher(crashing, "crashing_model"), paths,
                        LoopConfig(runs=1, trials=1))
    entry = loop.run_once(0)
    assert entry.status == "broken"
    assert "no idea" in entry.error


def test_the_researcher_is_told_where_things_stand(tmp_path):
    paths = _paths(tmp_path)
    Notebook(paths.notebook).append(
        make_entry("earlier", ("peak_set", "selfies", "gnn"), 0.25)
    )
    researcher = StubResearcher(name="stub2")
    loop = ResearchLoop(researcher, paths, LoopConfig(runs=1, trials=1))
    # One run is already in the notebook, so index 3 is the project's fifth.
    loop.run_once(3)
    context = researcher.seen[0]
    assert "earlier" in context.leaderboard
    assert "peak_set x selfies x gnn" in context.niches
    assert context.explore is True
    assert "peak_text" in context.inputs
    prompt = context.as_prompt()
    assert "must explore" in prompt
    assert "register_model" in prompt


# --- a run that never got a proposal ----------------------------------------

class FailingResearcher:
    """Stands in for `agy` timing out."""

    name = "failing"

    def __init__(self, error: Exception | None = None):
        self.error = error or ResearcherFailed("agy did not answer within 2400s")
        self.seen: list[Context] = []

    def propose(self, context: Context) -> Proposal:
        self.seen.append(context)
        raise self.error


def test_a_run_with_no_proposal_is_named_and_keeps_the_reason_short(tmp_path):
    paths = _paths(tmp_path)
    long_error = ResearcherFailed("timed out. " + "the whole prompt " * 200)
    loop = ResearchLoop(FailingResearcher(long_error), paths, LoopConfig(runs=1))
    entry = loop.run_once(0)
    assert entry.status == "broken"
    assert entry.model_name.startswith(NO_PROPOSAL_PREFIX)
    assert entry.model_name != "-"
    assert len(entry.error) <= 161


def test_a_failed_run_does_not_consume_an_idea(tmp_path):
    paths = _paths(tmp_path)
    paths.inbox.write_text(INBOX)
    loop = ResearchLoop(FailingResearcher(), paths, LoopConfig(runs=1))
    entry = loop.run_once(0)
    assert entry.idea_id == "first-idea"
    assert "## [ ] First idea" in paths.inbox.read_text()
    assert Inbox(paths.inbox).pending(), "the idea must still be waiting"
    assert not list(paths.reports.glob("*.md"))


def test_a_rejected_proposal_does_not_consume_an_idea(tmp_path):
    paths = _paths(tmp_path)
    paths.inbox.write_text(INBOX)
    bad = GOOD_MODULE.replace(
        "from nmr.registry import register_model",
        "import socket\nfrom nmr.registry import register_model",
    )
    loop = ResearchLoop(StubResearcher(bad, "bad_model"), paths, LoopConfig(runs=1))
    entry = loop.run_once(0)
    assert entry.status == "rejected"
    assert "## [ ] First idea" in paths.inbox.read_text()


def test_the_next_prompt_does_not_grow_with_each_failure(tmp_path):
    paths = _paths(tmp_path)
    researcher = FailingResearcher(
        ResearcherFailed("agy did not answer within 2400s")
    )
    # explore_every is pushed out of the way: an exploration run adds the
    # weak-niche and untried-cell lists, which is a deliberate, bounded block
    # and not what this test is about.
    loop = ResearchLoop(researcher, paths, LoopConfig(runs=4, explore_every=50))
    loop.run()
    sizes = [len(context.as_prompt()) for context in researcher.seen]
    # The failures are recorded, so the prompt may gain a line or two, but it
    # must not carry the failed command and its own prompt along with it.
    assert max(sizes) - min(sizes) < 400, sizes
    assert "You are the researcher" not in researcher.seen[-1].recent


def test_a_placeholder_name_is_never_offered_back_as_already_used(tmp_path):
    paths = _paths(tmp_path)
    researcher = FailingResearcher()
    loop = ResearchLoop(researcher, paths, LoopConfig(runs=2))
    loop.run()
    assert not any(
        name.startswith(NO_PROPOSAL_PREFIX)
        for name in researcher.seen[-1].already_used_names
    )


# --- scoring on a sample during the search ----------------------------------

def test_a_search_sample_is_fixed_and_marked_unconfirmed(tmp_path):
    paths = _paths(tmp_path)
    loop = ResearchLoop(StubResearcher(), paths,
                        LoopConfig(runs=1, trials=1, search_sample=1))
    entry = loop.run_once(0)
    assert entry.status == STATUS_SCORED
    assert entry.test_spectra == 1
    assert entry.confirmed is False
    # the same sample every run, so two runs can be compared
    _train, _val, test = loop.data()
    assert loop.test_for_search(test) == loop.test_for_search(test)
    assert Notebook(paths.notebook).unconfirmed()[0].model_name == "always_ethanol"


def test_a_full_run_is_confirmed_and_confirmation_rescores_everything(tmp_path):
    paths = _paths(tmp_path)
    loop = ResearchLoop(StubResearcher(), paths,
                        LoopConfig(runs=1, trials=1, search_sample=1))
    sampled = loop.run_once(0)
    confirmed = loop.confirm("always_ethanol")
    assert confirmed.confirmed is True
    assert confirmed.test_spectra == 2
    assert confirmed.hyperparameters == sampled.hyperparameters
    assert confirmed.test_metrics["top5"] == pytest.approx(0.5)
    assert not Notebook(paths.notebook).unconfirmed()


def test_confirming_a_model_that_was_never_scored_is_an_error(tmp_path):
    loop = ResearchLoop(StubResearcher(), _paths(tmp_path), LoopConfig(runs=1))
    with pytest.raises(ValueError, match="never been scored"):
        loop.confirm("no_such_model")


def test_the_prompt_rules_out_retrieval_explicitly():
    prompt = _context().as_prompt()
    assert "0% top-5" in prompt
    assert "Retrieval" in prompt
    assert "retrieval" not in prompt.split("## Answer format")[1], (
        "the answer format must not offer retrieval as an example family"
    )


# --- what the researcher is actually told --------------------------------------

def test_the_prompt_spells_out_every_field_of_the_data():
    """The best model yet written guessed seven names for the integration,
    found none of them, and silently scored with the integration discarded."""
    from nmr.agent.researcher import schema_text

    text = schema_text()
    for field_name in ("shift", "n_h", "multiplicity", "j_values", "width",
                       "molecular_formula", "solvent", "field_mhz"):
        assert field_name in text, field_name
    assert "INTEGRATION" in text
    assert "there is no field called integral" in text

    prompt = Context(
        leaderboard="", niches="", recent="", idea=None, explore=False,
        inputs=["peak_set"], outputs=["smiles"], already_used_names=[],
    ).as_prompt()
    assert "n_h" in prompt
    assert "top5_2d" in prompt
    assert "novel_candidate_rate" in prompt


def test_an_exploration_run_is_given_the_weak_and_untried_niches(tmp_path):
    paths = _paths(tmp_path)
    Notebook(paths.notebook).append(
        make_entry("earlier", ("peak_set", "selfies", "gnn"), 0.25)
    )
    researcher = StubResearcher(name="stub3")
    loop = ResearchLoop(researcher, paths, LoopConfig(runs=1, trials=1))
    loop.run_once(3)
    prompt = researcher.seen[0].as_prompt()
    assert "peak_set x selfies x gnn" in prompt  # the weakest scored niche
    assert "never tried at all" in prompt
    assert researcher.seen[0].untried  # computed, and now actually used


def test_the_leaderboard_shows_what_exposes_a_bought_score():
    from nmr.agent.notebook import metrics_line

    entry = make_entry("retriever", ("peak_set", "smiles", "retrieval"), 0.0)
    entry.test_metrics = {
        "top5": 0.0, "top5_2d": 0.0, "mean_best_of_5_tanimoto": 0.375,
        "formula_match": 0.546, "valid_smiles": 1.0, "coverage": 1.0,
        "novel_candidate_rate": 0.0, "n_spectra": 200, "scorer_version": 2,
    }
    entry.confirmed = False
    line = metrics_line(entry)
    for shown in ("formula=0.55", "novel=0.00", "coverage=1.00", "n=200",
                  "not confirmed"):
        assert shown in line, shown


def test_a_partial_test_run_stays_off_the_leaderboard(tmp_path):
    paths = _paths(tmp_path)
    loop = ResearchLoop(StubResearcher(), paths,
                        LoopConfig(runs=1, trials=1, test_limit=1))
    entry = loop.run_once(0)
    assert entry.status == STATUS_SCORED
    assert entry.confirmed is False
    # The notebook keeps it; the leaderboard, where runs are compared, does not.
    assert not paths.leaderboard.exists()
    assert Notebook(paths.notebook).entries()[-1].model_name == entry.model_name


def test_a_full_test_run_reaches_the_leaderboard_with_its_scorer_version(tmp_path):
    paths = _paths(tmp_path)
    loop = ResearchLoop(StubResearcher(), paths, LoopConfig(runs=1, trials=1))
    entry = loop.run_once(0)
    assert entry.confirmed is True
    line = json.loads(paths.leaderboard.read_text().splitlines()[-1])
    assert line["scorer_version"] == 2
    assert line["confirmed"] is True
    assert "novel_candidate_rate" in line
