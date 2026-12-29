"""Tests for scorer version enforcement and comparable leaderboard ranking."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent import loop as loop_module  # noqa: E402
from nmr.agent.loop import (  # noqa: E402
    LoopConfig,
    LoopPaths,
    ResearchLoop,
    StaleScorerError,
)
from nmr.agent.notebook import (  # noqa: E402
    Entry,
    IncomparableScorerError,
    NicheGrid,
    Notebook,
    SCORER_VERSION,
    STATUS_SCORED,
    leaderboard_lines,
    metrics_line,
    rank_entries,
)
from nmr.agent.researcher import Context, Proposal  # noqa: E402
from nmr.chem.checkers import molecular_formula  # noqa: E402
from nmr.data.schema import Peak, Record, Spectrum, records_to_frame  # noqa: E402
from nmr.eval import evaluate as eval_module  # noqa: E402


SIMPLE_MODEL = textwrap.dedent(
    """\
    from nmr.models.base import BaseModel, Candidate, normalise
    from nmr.registry import register_model


    @register_model("scorer_check_ethanol")
    class ScorerCheckEthanol(BaseModel):
        input_representation = "peak_text"
        output_representation = "smiles"
        family = "rules"

        SEARCH_SPACE = {"confidence": ("float", 0.2, 0.8)}

        def __init__(self, confidence: float = 0.5):
            self.confidence = confidence

        def fit(self, records):
            return self

        def predict(self, spectrum, top_k=5):
            return normalise([Candidate("CCO", self.confidence)], top_k)
    """
)


@pytest.fixture(autouse=True)
def clean_experiments():
    from nmr.registry import experiments_dir

    before = set(experiments_dir().glob("*.py")) if experiments_dir().exists() else set()
    yield
    if experiments_dir().exists():
        for path in set(experiments_dir().glob("*.py")) - before:
            path.unlink()


class _StubResearcher:
    name = "stub"

    def __init__(self) -> None:
        self.called = 0

    def propose(self, context: Context) -> Proposal:
        self.called += 1
        return Proposal(
            hypothesis="check scorer announcement",
            model_name="scorer_check_ethanol",
            code=SIMPLE_MODEL,
            niche=("peak_text", "smiles", "rules"),
            researcher=self.name,
        )


def _record(smiles: str, shifts: list[float]) -> Record:
    return Record(
        record_id=smiles,
        source="synthetic",
        smiles=smiles,
        simulated=False,
        spectrum=Spectrum(
            peaks=tuple(Peak(shift=s, n_h=1, multiplicity="s") for s in shifts),
            molecular_formula=molecular_formula(smiles),
        ),
    )


def _make_loop_paths(tmp_path: Path) -> LoopPaths:
    records = [_record("CCO", [3.7, 1.2]), _record("Cc1ccccc1", [7.2, 2.3])]
    frame = records_to_frame(records)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "eval_set"):
        frame.to_parquet(data_dir / f"{split_name}.parquet", index=False)
    return LoopPaths(
        train=data_dir / "train.parquet",
        validation=data_dir / "val.parquet",
        test=data_dir / "eval_set.parquet",
        notebook=tmp_path / "results/notebook.jsonl",
        leaderboard=tmp_path / "results/leaderboard.jsonl",
        inbox=tmp_path / "inbox.md",
        reports=tmp_path / "reports",
    )


def _scored_entry(name: str, top5_2d: float, version: int, niche=None) -> Entry:
    return Entry(
        run_id=name,
        hypothesis="h",
        model_name=name,
        status=STATUS_SCORED,
        niche=niche or ("peak_set", "smiles", "transformer"),
        test_metrics={
            "top5_2d": top5_2d,
            "top5": top5_2d,
            "mean_best_of_5_tanimoto": 0.4,
            "formula_match": 1.0,
            "valid_smiles": 1.0,
            "coverage": 1.0,
            "n_spectra": 100,
            "scorer_version": version,
        },
    )


def test_run_announces_scorer_version_before_tuning_and_updates_status(
    tmp_path, capsys
):
    lp = _make_loop_paths(tmp_path)
    status_file = tmp_path / "results/status.json"
    status_file.parent.mkdir(parents=True, exist_ok=True)
    status_file.write_text(json.dumps({"runs_total": 4}))

    loop = ResearchLoop(_StubResearcher(), lp, LoopConfig(runs=1, trials=1))
    entry = loop.run_once(0)
    assert entry.status == STATUS_SCORED

    output = capsys.readouterr().out
    scorer_pos = output.find(f"scorer: v{SCORER_VERSION}")
    tuning_pos = output.find("tuning ")
    assert scorer_pos != -1, output
    assert tuning_pos != -1 and scorer_pos < tuning_pos, output

    saved = json.loads(status_file.read_text())
    assert saved["scorer_version"] == SCORER_VERSION
    assert saved["sanity_filter"] is True
    assert saved["runs_total"] == 4


def test_stale_in_memory_scorer_stops_before_calling_researcher(
    tmp_path, monkeypatch
):
    lp = _make_loop_paths(tmp_path)
    researcher = _StubResearcher()
    monkeypatch.setattr(eval_module, "SCORER_VERSION", SCORER_VERSION - 1)
    loop = ResearchLoop(researcher, lp, LoopConfig(runs=1, trials=1))

    with pytest.raises(StaleScorerError, match="working copy is stale"):
        loop.run_once(0)
    assert researcher.called == 0


def test_notebook_with_newer_scorer_version_stops_stale_working_copy(tmp_path):
    lp = _make_loop_paths(tmp_path)
    Notebook(lp.notebook).append(
        _scored_entry("future_model", 0.5, SCORER_VERSION + 1)
    )
    researcher = _StubResearcher()
    loop = ResearchLoop(researcher, lp, LoopConfig(runs=1, trials=1))

    with pytest.raises(StaleScorerError, match="working copy is stale"):
        loop.run_once(0)
    assert researcher.called == 0


def test_checked_out_higher_scorer_on_disk_stops_run(tmp_path):
    lp = _make_loop_paths(tmp_path)
    fake_eval = tmp_path / "src/nmr/eval/evaluate.py"
    fake_eval.parent.mkdir(parents=True, exist_ok=True)
    fake_eval.write_text(f"SCORER_VERSION = {SCORER_VERSION + 2}\n")

    researcher = _StubResearcher()
    loop = ResearchLoop(researcher, lp, LoopConfig(runs=1, trials=1))

    with pytest.raises(StaleScorerError, match="working copy is stale"):
        loop.run_once(0)
    assert researcher.called == 0


def test_evaluate_returning_lower_scorer_version_is_refused(
    tmp_path, monkeypatch
):
    lp = _make_loop_paths(tmp_path)
    real_evaluate = loop_module.evaluate

    def downgraded(*args, **kwargs):
        report = real_evaluate(*args, **kwargs)
        report.metrics["scorer_version"] = SCORER_VERSION - 1
        return report

    monkeypatch.setattr(loop_module, "evaluate", downgraded)
    loop = ResearchLoop(_StubResearcher(), lp, LoopConfig(runs=1, trials=1))

    with pytest.raises(StaleScorerError, match="working copy is stale"):
        loop.run_once(0)
    assert Notebook(lp.notebook).scored() == []


def test_rank_entries_refuses_mixed_scorer_versions():
    old = _scored_entry("v2_model", 0.40, 2)
    new = _scored_entry("v3_model", 0.25, 3)

    with pytest.raises(IncomparableScorerError, match="v2, v3"):
        rank_entries([old, new])


def test_leaderboard_separates_scorer_versions_and_does_not_mix_rankings(
    tmp_path,
):
    book = Notebook(tmp_path / "notebook.jsonl")
    book.append(_scored_entry("old_high", 0.42, 2))
    book.append(_scored_entry("new_lower", 0.28, 3))
    book.append(_scored_entry("new_higher", 0.31, 3))

    # Notebook.best() only ranks the newest scorer version present.
    assert [e.model_name for e in book.best(10)] == ["new_higher", "new_lower"]
    assert [e.model_name for e in book.best(10, scorer_version=2)] == ["old_high"]

    # leaderboard_lines shows each version in its own section, never mixed.
    text = leaderboard_lines(book, 10)
    assert "scorer v3" in text
    assert "not ranked against v3" in text
    assert text.index("new_higher") < text.index("new_lower") < text.index("old_high")
    assert f"scorer=v{SCORER_VERSION}" in metrics_line(book.best(1)[0])


def test_niche_grid_prefers_newer_scorer_version_over_older_score():
    niche = ("peak_set", "smiles", "gnn")
    grid = NicheGrid([
        _scored_entry("old_unfiltered", 0.45, 2, niche=niche),
        _scored_entry("new_filtered", 0.22, 3, niche=niche),
    ])
    assert grid.best_by_niche[niche].model_name == "new_filtered"
