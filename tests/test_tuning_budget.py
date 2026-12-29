"""Tests for wall-clock tuning budgets and winning-model reuse."""

from __future__ import annotations

import builtins
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent.loop import LoopConfig, LoopPaths, ResearchLoop  # noqa: E402
from nmr.agent.notebook import STATUS_SCORED  # noqa: E402
from nmr.agent.researcher import Context, Proposal  # noqa: E402
from nmr.agent.tuning import DEFAULT_TUNING_BUDGET_S, tune  # noqa: E402
from nmr.chem.checkers import molecular_formula  # noqa: E402
from nmr.data.schema import Peak, Record, Spectrum, records_to_frame  # noqa: E402
from nmr.models.base import BaseModel, Candidate, normalise  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_experiments():
    from nmr.registry import experiments_dir

    before = set(experiments_dir().glob("*.py")) if experiments_dir().exists() else set()
    yield
    if experiments_dir().exists():
        for path in set(experiments_dir().glob("*.py")) - before:
            path.unlink()


def _record(smiles: str, shifts: list[float]) -> Record:
    return Record(
        record_id=smiles,
        source="unit",
        smiles=smiles,
        simulated=False,
        spectrum=Spectrum(
            peaks=tuple(Peak(shift=s, n_h=1, multiplicity="s") for s in shifts),
            molecular_formula=molecular_formula(smiles),
        ),
    )


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _TimedModel(BaseModel):
    input_representation = "peak_text"
    output_representation = "smiles"
    family = "rules"

    def __init__(
        self,
        *,
        pick: str = "CCO",
        clock: _FakeClock | None = None,
        fit_seconds: float = 0.0,
        created: list | None = None,
    ) -> None:
        self.pick = pick
        self._clock = clock
        self._fit_seconds = fit_seconds
        self.fit_calls = 0
        if created is not None:
            created.append(self)

    def fit(self, records):
        self.fit_calls += 1
        if self._clock is not None:
            self._clock.advance(self._fit_seconds)
        return self

    def predict(self, spectrum, top_k=5):
        return normalise([Candidate(self.pick, 0.9)], top_k)


def _sample_records() -> list[Record]:
    return [_record("CCO", [3.7, 1.2]), _record("Cc1ccccc1", [7.2, 2.3])]


def test_tune_returns_the_winning_fitted_model_instance():
    records = _sample_records()
    created: list[_TimedModel] = []

    def build(pick: str):
        return _TimedModel(pick=pick, created=created)

    result = tune(
        build,
        records,
        records[:1],
        {"pick": ("categorical", ["CCC", "CCO"])},
        trials=4,
        seed=0,
    )
    assert result.best_model is not None
    assert result.best_model in created
    assert result.best_model.fit_calls == 1
    assert result.best_model.pick == result.best_params["pick"]
    assert result.best_params["pick"] == "CCO"
    assert result.stopped_early is False


def test_tune_without_space_also_returns_fitted_model():
    records = _sample_records()
    clock = _FakeClock()

    def build():
        return _TimedModel(pick="CCO", clock=clock, fit_seconds=12.5)

    result = tune(build, records, records[:1], None, clock=clock)
    assert result.searcher == "none"
    assert result.trials == 1
    assert result.best_model is not None
    assert result.best_model.fit_calls == 1
    assert result.elapsed_s == pytest.approx(12.5)
    assert result.stopped_early is False


def test_tune_stops_early_when_next_trial_would_exceed_budget():
    records = _sample_records()
    clock = _FakeClock()
    created: list[_TimedModel] = []

    def build(pick: str):
        return _TimedModel(pick=pick, clock=clock, fit_seconds=40.0, created=created)

    result = tune(
        build,
        records,
        records[:1],
        {"pick": ("categorical", ["CCC", "CCO"])},
        trials=6,
        time_budget_s=100.0,
        clock=clock,
    )
    assert result.trials == 2
    assert len(created) == 2
    assert result.stopped_early is True
    assert result.elapsed_s == pytest.approx(80.0)
    assert result.best_model in created


def test_tune_always_finishes_at_least_one_trial_even_when_over_budget():
    records = _sample_records()
    clock = _FakeClock()

    def build(pick: str):
        return _TimedModel(pick=pick, clock=clock, fit_seconds=50.0)

    result = tune(
        build,
        records,
        records[:1],
        {"pick": ("categorical", ["CCO", "CCC"])},
        trials=6,
        time_budget_s=10.0,
        clock=clock,
    )
    assert result.trials == 1
    assert result.stopped_early is True
    assert result.best_model is not None
    assert result.elapsed_s == pytest.approx(50.0)


def test_tune_zero_or_none_budget_runs_all_trials():
    records = _sample_records()
    for budget in (None, 0.0):
        clock = _FakeClock()

        def build(pick: str, _clock=clock):
            return _TimedModel(pick=pick, clock=_clock, fit_seconds=500.0)

        result = tune(
            build,
            records,
            records[:1],
            {"pick": ("categorical", ["CCO", "CCC"])},
            trials=3,
            time_budget_s=budget,
            clock=clock,
        )
        assert result.trials == 3
        assert result.stopped_early is False


def test_tune_budget_works_with_random_search_fallback(monkeypatch):
    real_import = builtins.__import__

    def no_optuna(name, *args, **kwargs):
        if name == "optuna" or name.startswith("optuna."):
            raise ImportError("optuna disabled")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_optuna)
    records = _sample_records()
    clock = _FakeClock()

    def build(pick: str):
        return _TimedModel(pick=pick, clock=clock, fit_seconds=35.0)

    result = tune(
        build,
        records,
        records[:1],
        {"pick": ("categorical", ["CCO", "CCC"])},
        trials=6,
        time_budget_s=90.0,
        clock=clock,
    )
    assert result.searcher == "random"
    assert result.trials == 2
    assert result.stopped_early is True
    assert result.best_model is not None


def test_tune_forwards_sanity_filter(monkeypatch):
    import nmr.agent.tuning as tuning_mod

    seen: list[bool] = []
    real_eval = tuning_mod.evaluate

    def spy_eval(*args, **kwargs):
        seen.append(bool(kwargs.get("sanity_filter", True)))
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(tuning_mod, "evaluate", spy_eval)
    records = _sample_records()
    tune(
        lambda pick="CCO": _TimedModel(pick=pick),
        records,
        records[:1],
        {"pick": ("categorical", ["CCO"])},
        trials=1,
        sanity_filter=False,
    )
    assert seen == [False]


COUNTING_MODEL = textwrap.dedent(
    """\
    from nmr.models.base import BaseModel, Candidate, normalise
    from nmr.registry import register_model

    FIT_CALLS = 0


    @register_model("counting_reuse_model")
    class CountingReuseModel(BaseModel):
        input_representation = "peak_text"
        output_representation = "smiles"
        family = "rules"

        SEARCH_SPACE = {"confidence": ("float", 0.2, 0.9)}

        def __init__(self, confidence: float = 0.5):
            self.confidence = confidence
            self.fitted = False

        def fit(self, records):
            global FIT_CALLS
            FIT_CALLS += 1
            self.fitted = True
            return self

        def predict(self, spectrum, top_k=5):
            assert self.fitted
            return normalise([Candidate("CCO", self.confidence)], top_k)
    """
)

NO_SPACE_MODEL = textwrap.dedent(
    """\
    from nmr.models.base import BaseModel, Candidate, normalise
    from nmr.registry import register_model

    FIT_CALLS = 0


    @register_model("counting_nospace_model")
    class CountingNoSpaceModel(BaseModel):
        input_representation = "peak_text"
        output_representation = "smiles"
        family = "rules"

        def fit(self, records):
            global FIT_CALLS
            FIT_CALLS += 1
            return self

        def predict(self, spectrum, top_k=5):
            return normalise([Candidate("CCO", 0.8)], top_k)
    """
)


class _StubResearcher:
    name = "stub"

    def __init__(self, code: str, model_name: str) -> None:
        self.code = code
        self.model_name = model_name

    def propose(self, context: Context) -> Proposal:
        return Proposal(
            hypothesis="reuse the winning fitted model",
            model_name=self.model_name,
            code=self.code,
            niche=("peak_text", "smiles", "rules"),
            researcher=self.name,
        )


def _loop_paths(tmp_path: Path) -> LoopPaths:
    frame = records_to_frame(_sample_records())
    (tmp_path / "data").mkdir()
    for split in ("train", "val", "eval"):
        frame.to_parquet(tmp_path / f"data/{split}.parquet", index=False)
    return LoopPaths(
        train=tmp_path / "data/train.parquet",
        validation=tmp_path / "data/val.parquet",
        test=tmp_path / "data/eval.parquet",
        notebook=tmp_path / "results/notebook.jsonl",
        leaderboard=tmp_path / "results/leaderboard.jsonl",
        inbox=tmp_path / "inbox.md",
        reports=tmp_path / "reports",
    )


def test_loop_reuses_winning_fitted_model_without_refitting(tmp_path):
    lp = _loop_paths(tmp_path)
    loop = ResearchLoop(
        _StubResearcher(COUNTING_MODEL, "counting_reuse_model"),
        lp,
        LoopConfig(runs=1, trials=3, tuning_budget_s=DEFAULT_TUNING_BUDGET_S),
    )
    entry = loop.run_once(0)
    assert entry.status == STATUS_SCORED
    assert entry.val_metrics["trials"] == 3.0
    assert "tuning_seconds" in entry.val_metrics

    import nmr.models.experiments.counting_reuse_model as mod

    # Exactly one fit per trial: the winning model is reused directly for scoring.
    assert mod.FIT_CALLS == 3


def test_loop_fits_once_when_model_declares_no_search_space(tmp_path):
    lp = _loop_paths(tmp_path)
    loop = ResearchLoop(
        _StubResearcher(NO_SPACE_MODEL, "counting_nospace_model"),
        lp,
        LoopConfig(runs=1, trials=3),
    )
    entry = loop.run_once(0)
    assert entry.status == STATUS_SCORED

    import nmr.models.experiments.counting_nospace_model as mod

    assert mod.FIT_CALLS == 1


def test_loop_forwards_tuning_budget_and_stops_early(tmp_path, monkeypatch):
    import nmr.agent.tuning as tuning_mod

    clock = _FakeClock()
    real_eval = tuning_mod.evaluate

    def slow_eval(*args, **kwargs):
        clock.advance(45.0)
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(tuning_mod, "evaluate", slow_eval)
    monkeypatch.setattr(tuning_mod.time, "monotonic", clock)

    lp = _loop_paths(tmp_path)
    budget_model = (
        COUNTING_MODEL
        .replace("counting_reuse_model", "counting_budget_model")
        .replace("CountingReuseModel", "CountingBudgetModel")
    )
    loop = ResearchLoop(
        _StubResearcher(budget_model, "counting_budget_model"),
        lp,
        LoopConfig(runs=1, trials=6, tuning_budget_s=100.0),
    )
    entry = loop.run_once(0)
    assert entry.status == STATUS_SCORED
    assert entry.val_metrics["trials"] == 2.0
    assert entry.val_metrics["tuning_seconds"] == pytest.approx(90.0)

    import nmr.models.experiments.counting_budget_model as mod

    # 2 budgeted trials and zero post-tuning refit.
    assert mod.FIT_CALLS == 2
