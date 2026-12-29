"""Tests for crossover runs that cross-breed the two best models."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent.crossover import (  # noqa: E402
    crossover_notes,
    excerpt_source,
    format_crossover_prompt,
    prediction_complementarity,
    resolve_model_source,
    select_parents,
)
from nmr.agent.inbox import Inbox  # noqa: E402
from nmr.agent.loop import LoopConfig, LoopPaths, ResearchLoop  # noqa: E402
from nmr.agent.notebook import (  # noqa: E402
    Entry,
    Notebook,
    STATUS_SCORED,
)
from nmr.agent.predictions import save_predictions  # noqa: E402
from nmr.agent.researcher import (  # noqa: E402
    Context,
    Proposal,
    ResearcherFailed,
    ScriptedResearcher,
)
from nmr.chem.checkers import molecular_formula  # noqa: E402
from nmr.data.schema import Peak, Record, Spectrum, records_to_frame  # noqa: E402
from nmr.eval.evaluate import SCORER_VERSION  # noqa: E402
from nmr.models.base import Candidate  # noqa: E402


@pytest.fixture(autouse=True)
def clean_experiments():
    """Remove any model written during a test."""
    from nmr.registry import experiments_dir

    before = (
        set(experiments_dir().glob("*.py"))
        if experiments_dir().exists()
        else set()
    )
    yield
    if experiments_dir().exists():
        for path in set(experiments_dir().glob("*.py")) - before:
            path.unlink()


def _record(rid: str, smiles: str, shifts: list[float]) -> Record:
    return Record(
        record_id=rid,
        source="synthetic",
        smiles=smiles,
        simulated=False,
        spectrum=Spectrum(
            peaks=tuple(Peak(shift=s, n_h=1, multiplicity="s") for s in shifts),
            molecular_formula=molecular_formula(smiles),
        ),
    )


def _model_source(name: str, marker: str, smiles: str = "CCO") -> str:
    return textwrap.dedent(
        f'''\
        """Model {name}: {marker}."""

        from nmr.models.base import BaseModel, Candidate, normalise
        from nmr.registry import register_model


        @register_model("{name}")
        class Model_{name}(BaseModel):
            input_representation = "peak_set"
            output_representation = "smiles"
            family = "hybrid"

            def __init__(self, scale: float = 0.5):
                self.scale = scale

            def fit(self, records):
                return self

            def predict(self, spectrum, top_k=5):
                # {marker}
                return normalise([Candidate("{smiles}", self.scale)], top_k)
        '''
    )


def _scored_entry(
    run_id: str,
    model_name: str,
    top5_2d: float,
    code_path: Path | str | None,
    *,
    niche: tuple[str, str, str] = ("peak_set", "smiles", "hybrid"),
    scorer_version: int = SCORER_VERSION,
    confirmed: bool = True,
    strata: dict | None = None,
    predictions_path: str | None = None,
) -> Entry:
    return Entry(
        run_id=run_id,
        hypothesis=f"Hypothesis for {model_name}",
        model_name=model_name,
        status=STATUS_SCORED,
        niche=niche,
        code_path=str(code_path) if code_path is not None else None,
        predictions_path=predictions_path,
        hyperparameters={"lr": 0.001},
        test_metrics={
            "top5_2d": top5_2d,
            "top5": top5_2d,
            "mean_best_of_5_tanimoto": 0.5,
            "mean_best_of_5_tanimoto_answered": 0.5,
            "formula_match": 1.0,
            "sane_candidate_rate": 1.0,
            "sanity_filter": True,
            "valid_smiles": 1.0,
            "coverage": 1.0,
            "n_spectra": 100,
            "scorer_version": scorer_version,
        },
        strata=strata or {},
        test_spectra=100,
        confirmed=confirmed,
    )


def _make_paths(tmp_path: Path, records: list[Record]) -> LoopPaths:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_frame = records_to_frame([_record("train-1", "C", [0.2])])
    eval_frame = records_to_frame(records)
    train_frame.to_parquet(data_dir / "train.parquet", index=False)
    eval_frame.to_parquet(data_dir / "val.parquet", index=False)
    eval_frame.to_parquet(data_dir / "eval_set.parquet", index=False)
    return LoopPaths(
        train=data_dir / "train.parquet",
        validation=data_dir / "val.parquet",
        test=data_dir / "eval_set.parquet",
        notebook=tmp_path / "results/notebook.jsonl",
        leaderboard=tmp_path / "results/leaderboard.jsonl",
        inbox=tmp_path / "ideas/inbox.md",
        reports=tmp_path / "ideas/reports",
    )


# -- parent selection -------------------------------------------------------


def test_select_parents_picks_top_two_in_latest_scorer_skipping_ensembles(tmp_path):
    nb = Notebook(tmp_path / "results/notebook.jsonl")
    src_dir = tmp_path / "models"
    src_dir.mkdir()
    p_old = src_dir / "old_king.py"
    p_a = src_dir / "alpha.py"
    p_b = src_dir / "beta.py"
    p_c = src_dir / "gamma.py"
    p_old.write_text(_model_source("old_king", "OLD"))
    p_a.write_text(_model_source("alpha", "ALPHA"))
    p_b.write_text(_model_source("beta", "BETA"))
    p_c.write_text(_model_source("gamma", "GAMMA"))

    # Higher score on an older scorer version must not beat the latest version.
    nb.append(_scored_entry("r0", "old_king", 0.99, p_old, scorer_version=2))
    # Pooled ensemble has no model code and must be skipped.
    nb.append(
        _scored_entry(
            "r1",
            "pool_top",
            0.95,
            None,
            niche=("pooled_predictions", "smiles", "ensemble"),
            scorer_version=SCORER_VERSION,
        )
    )
    nb.append(_scored_entry("r2", "gamma", 0.15, p_c, scorer_version=SCORER_VERSION))
    nb.append(_scored_entry("r3", "alpha", 0.42, p_a, scorer_version=SCORER_VERSION))
    nb.append(_scored_entry("r4", "beta", 0.37, p_b, scorer_version=SCORER_VERSION))
    # Duplicate weaker run of alpha should not take both parent slots.
    nb.append(_scored_entry("r5", "alpha", 0.39, p_a, scorer_version=SCORER_VERSION))

    first, second = select_parents(nb, root=tmp_path)
    assert first.model_name == "alpha"
    assert second.model_name == "beta"
    assert "ALPHA" in first.source
    assert "BETA" in second.source


def test_select_parents_distinct_niches_skips_same_niche(tmp_path):
    nb = Notebook(tmp_path / "results/notebook.jsonl")
    src_dir = tmp_path / "models"
    src_dir.mkdir()
    for name in ("h1", "h2", "t1"):
        (src_dir / f"{name}.py").write_text(_model_source(name, name.upper()))

    nb.append(_scored_entry("r1", "h1", 0.40, src_dir / "h1.py", niche=("peak_set", "smiles", "hybrid")))
    nb.append(_scored_entry("r2", "h2", 0.39, src_dir / "h2.py", niche=("peak_set", "smiles", "hybrid")))
    nb.append(_scored_entry("r3", "t1", 0.31, src_dir / "t1.py", niche=("binned_grid", "selfies", "transformer")))

    first, second = select_parents(nb, distinct_niches=True, root=tmp_path)
    assert (first.model_name, second.model_name) == ("h1", "t1")

    nb_single = Notebook(tmp_path / "results/single_niche.jsonl")
    nb_single.append(_scored_entry("r1", "h1", 0.40, src_dir / "h1.py"))
    nb_single.append(_scored_entry("r2", "h2", 0.39, src_dir / "h2.py"))
    with pytest.raises(ValueError, match="distinct niches"):
        select_parents(nb_single, distinct_niches=True, root=tmp_path)


def test_select_parents_explicit_names_and_errors(tmp_path):
    nb = Notebook(tmp_path / "results/notebook.jsonl")
    src_dir = tmp_path / "models"
    src_dir.mkdir()
    for name in ("m1", "m2", "m3"):
        (src_dir / f"{name}.py").write_text(_model_source(name, name.upper()))
    nb.append(_scored_entry("r1", "m1", 0.50, src_dir / "m1.py"))
    nb.append(_scored_entry("r2", "m2", 0.40, src_dir / "m2.py"))
    nb.append(_scored_entry("r3", "m3", 0.10, src_dir / "m3.py"))

    p1, p2 = select_parents(nb, model_names=("m3", "m2"), root=tmp_path)
    assert (p1.model_name, p2.model_name) == ("m3", "m2")

    with pytest.raises(ValueError, match="two distinct"):
        select_parents(nb, model_names=("m1", "m1"), root=tmp_path)
    with pytest.raises(ValueError, match="no scored run"):
        select_parents(nb, model_names=("m1", "missing"), root=tmp_path)


def test_resolve_model_source_recovers_foreign_checkout_path(tmp_path):
    exp_dir = tmp_path / "src/nmr/models/experiments"
    exp_dir.mkdir(parents=True)
    local_file = exp_dir / "portable_model.py"
    local_file.write_text(_model_source("portable_model", "PORTABLE"))

    entry = _scored_entry(
        "r1",
        "portable_model",
        0.30,
        "/other-machine/old-dir/src/nmr/models/experiments/portable_model.py",
    )
    resolved = resolve_model_source(entry, root=tmp_path)
    assert resolved == local_file.resolve()


# -- excerpting & prompt formatting -----------------------------------------


def test_excerpt_source_includes_ast_outline_for_large_files():
    short = "x = 1\n"
    assert excerpt_source(short, 100) == short

    middle_defs = "\n\n".join(
        f"def helper_{i}(x):\n    \"\"\"Step {i} helper.\"\"\"\n    return x + {i}\n"
        + ("    # padding line to stretch middle section\n" * 6)
        for i in range(25)
    )
    big = (
        "import math\n\n"
        + middle_defs
        + "\n\nclass FinalModel:\n    def predict(self, s):\n        return []\n"
    )
    trimmed = excerpt_source(big, 1500)
    assert "import math" in trimmed
    assert "class FinalModel:" in trimmed
    assert "Definitions in the omitted middle:" in trimmed
    assert "def helper_" in trimmed
    assert len(trimmed) < len(big)


def test_format_crossover_prompt_shows_strata_and_prediction_disagreement(tmp_path):
    nb = Notebook(tmp_path / "results/notebook.jsonl")
    src_dir = tmp_path / "models"
    src_dir.mkdir()
    pa = src_dir / "peak_model.py"
    pb = src_dir / "grid_model.py"
    pa.write_text(_model_source("peak_model", "PEAK_ENCODER"))
    pb.write_text(_model_source("grid_model", "GRID_ENCODER"))

    recs = [_record("s1", "CCO", [1.2]), _record("s2", "CCC", [0.9])]
    pred_a = tmp_path / "preds_a.jsonl"
    pred_b = tmp_path / "preds_b.jsonl"
    save_predictions(
        pred_a,
        recs,
        [[Candidate("CCO", 0.7)], [Candidate("CCC", 0.8)]],
        sanity_filter=False,
        already_normalised=True,
    )
    save_predictions(
        pred_b,
        recs,
        [[Candidate("COC", 0.7)], [Candidate("CCC", 0.8)]],
        sanity_filter=False,
        already_normalised=True,
    )

    nb.append(
        _scored_entry(
            "r1",
            "peak_model",
            0.35,
            pa,
            niche=("peak_set", "smiles", "gnn"),
            strata={"source": {"nmrtrans": {"top5_2d": 0.45, "n_spectra": 50}, "nmrshiftdb2": {"top5_2d": 0.25, "n_spectra": 50}}},
            predictions_path=str(pred_a),
        )
    )
    nb.append(
        _scored_entry(
            "r2",
            "grid_model",
            0.34,
            pb,
            niche=("binned_grid", "selfies", "transformer"),
            strata={"source": {"nmrtrans": {"top5_2d": 0.30, "n_spectra": 50}, "nmrshiftdb2": {"top5_2d": 0.38, "n_spectra": 50}}},
            predictions_path=str(pred_b),
        )
    )

    parents = select_parents(nb, root=tmp_path)
    overlap = prediction_complementarity(parents[0], parents[1], root=tmp_path)
    assert "50.0%" in overlap

    body = format_crossover_prompt(parents, root=tmp_path)
    assert "PEAK_ENCODER" in body
    assert "GRID_ENCODER" in body
    assert "peak_model +0.150" in body
    assert "grid_model +0.130" in body
    assert "Saved-guess disagreement:" in body

    ctx = Context(
        leaderboard="lb",
        niches="niches",
        recent="recent",
        idea="should not appear",
        explore=True,
        inputs=["peak_set"],
        outputs=["smiles"],
        already_used_names=["peak_model", "grid_model"],
        crossover_prompt=body,
        crossover_compact_prompt="COMPACT_PARENTS",
    )
    full_prompt = ctx.as_prompt()
    assert "## Crossover task" in full_prompt
    assert "PEAK_ENCODER" in full_prompt
    assert "## This run must explore" not in full_prompt

    compact_prompt = ctx.as_compact_prompt()
    assert "## Crossover task" in compact_prompt
    assert "COMPACT_PARENTS" in compact_prompt
    assert "## This run must explore" not in compact_prompt


# -- end-to-end crossover run & CLI -----------------------------------------


class _StubCrossoverResearcher:
    name = "stub:crossover"
    consumes_ideas = True

    def __init__(self, child_name: str, child_code: str) -> None:
        self.child_name = child_name
        self.child_code = child_code
        self.seen_contexts: list[Context] = []

    def propose(self, context: Context) -> Proposal:
        self.seen_contexts.append(context)
        return Proposal(
            hypothesis="Combine both parent encoders into one model.",
            model_name=self.child_name,
            code=self.child_code,
            niche=("peak_set", "smiles", "hybrid"),
            notes="merged strengths",
            researcher=self.name,
        )


def test_loop_crossover_runs_end_to_end_without_touching_inbox(tmp_path):
    records = [_record("e1", "CCO", [1.2, 3.6]), _record("e2", "COC", [3.3])]
    paths = _make_paths(tmp_path, records)

    # Queue a user idea to verify crossover leaves the inbox untouched.
    paths.inbox.parent.mkdir(parents=True, exist_ok=True)
    paths.inbox.write_text("## [ ] Untouched user idea\n\nKeep waiting.\n")

    src_dir = tmp_path / "parents"
    src_dir.mkdir()
    pa = src_dir / "parent_one.py"
    pb = src_dir / "parent_two.py"
    pa.write_text(_model_source("parent_one", "PARENT_ONE_SIGNAL"))
    pb.write_text(_model_source("parent_two", "PARENT_TWO_SIGNAL"))

    nb = Notebook(paths.notebook)
    nb.append(_scored_entry("r1", "parent_one", 0.30, pa))
    nb.append(_scored_entry("r2", "parent_two", 0.28, pb))

    child_code = _model_source("hybrid_child_test_model", "CHILD_MERGED", smiles="CCO")
    researcher = _StubCrossoverResearcher("hybrid_child_test_model", child_code)
    loop = ResearchLoop(
        researcher=researcher,
        paths=paths,
        config=LoopConfig(trials=1, sanity_filter=True),
    )

    entry = loop.crossover()
    assert entry.status == STATUS_SCORED
    assert entry.model_name == "hybrid_child_test_model"
    assert entry.idea_source == "crossover"
    assert crossover_notes(select_parents(Notebook(paths.notebook), model_names=("parent_one", "parent_two"), root=tmp_path)) in entry.notes
    assert entry.predictions_path and Path(entry.predictions_path).is_file()

    # Researcher actually received both parent implementations and scores.
    assert len(researcher.seen_contexts) == 1
    prompt = researcher.seen_contexts[0].as_prompt()
    assert "PARENT_ONE_SIGNAL" in prompt
    assert "PARENT_TWO_SIGNAL" in prompt

    # Inbox idea was NOT consumed or ticked.
    assert [i.title for i in Inbox(paths.inbox).pending()] == ["Untouched user idea"]


def test_loop_crossover_rejects_scripted_researcher(tmp_path):
    records = [_record("e1", "CCO", [1.2])]
    paths = _make_paths(tmp_path, records)
    loop = ResearchLoop(
        researcher=ScriptedResearcher(),
        paths=paths,
        config=LoopConfig(trials=1),
    )
    with pytest.raises(ResearcherFailed, match="cannot run a crossover"):
        loop.crossover()


def test_cli_crossover_invokes_loop_crossover(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_agent_script", ROOT / "scripts/run_agent.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    records = [_record("e1", "CCO", [1.2])]
    paths = _make_paths(tmp_path, records)
    src_dir = tmp_path / "parents"
    src_dir.mkdir()
    pa = src_dir / "p_alpha.py"
    pb = src_dir / "p_beta.py"
    pa.write_text(_model_source("p_alpha", "ALPHA"))
    pb.write_text(_model_source("p_beta", "BETA"))
    nb = Notebook(paths.notebook)
    nb.append(_scored_entry("r1", "p_alpha", 0.30, pa))
    nb.append(_scored_entry("r2", "p_beta", 0.25, pb))

    child_code = _model_source("cli_child_test_model", "CLI_CHILD", smiles="CCO")
    stub = _StubCrossoverResearcher("cli_child_test_model", child_code)

    monkeypatch.setattr(module, "default_paths", lambda _root: paths)
    monkeypatch.setattr(module, "build_researcher", lambda *_a, **_kw: stub)

    rc = module.main(["--crossover", "--no-publish", "--trials", "1"])
    assert rc == 0
    scored_names = [e.model_name for e in Notebook(paths.notebook).scored()]
    assert "cli_child_test_model" in scored_names
