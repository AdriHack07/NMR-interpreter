"""Tests for saving and loading each model's five guesses per spectrum."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent.loop import LoopConfig, LoopPaths, ResearchLoop  # noqa: E402
from nmr.agent.notebook import Notebook, STATUS_SCORED  # noqa: E402
from nmr.agent.predictions import (  # noqa: E402
    RecordingModel,
    iter_predictions,
    load_predictions,
    save_predictions,
)
from nmr.agent.researcher import Context, Proposal  # noqa: E402
from nmr.chem.checkers import molecular_formula  # noqa: E402
from nmr.data.schema import Peak, Record, Spectrum, records_to_frame  # noqa: E402
from nmr.eval.evaluate import evaluate  # noqa: E402
from nmr.models.base import BaseModel, Candidate  # noqa: E402


PRED_MODEL_SOURCE = textwrap.dedent(
    """\
    from nmr.models.base import BaseModel, Candidate, normalise
    from nmr.registry import register_model


    @register_model("pred_saver_model")
    class PredSaverModel(BaseModel):
        input_representation = "peak_text"
        output_representation = "smiles"
        family = "rules"

        def fit(self, records):
            return self

        def predict(self, spectrum, top_k=5):
            return normalise(
                [
                    Candidate("CCO", 0.6),
                    Candidate("COC", 0.25),
                    Candidate("CCCCCCCC", 0.1),  # wrong formula, filtered when sanity on
                ],
                top_k,
            )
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

    def propose(self, context: Context) -> Proposal:
        return Proposal(
            hypothesis="save per-spectrum guesses",
            model_name="pred_saver_model",
            code=PRED_MODEL_SOURCE,
            niche=("peak_text", "smiles", "rules"),
            researcher=self.name,
        )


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


def _make_loop_paths(tmp_path: Path) -> LoopPaths:
    records = [
        _record("spec-ethanol", "CCO", [3.7, 1.2]),
        _record("spec-toluene", "Cc1ccccc1", [7.2, 2.3]),
    ]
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


def test_recording_model_does_not_change_evaluate_metrics():
    records = [
        _record("spec-1", "CCO", [3.7, 1.2]),
        _record("spec-2", "Cc1ccccc1", [7.2, 2.3]),
    ]

    class _CountingModel(BaseModel):
        name = "counting"

        def __init__(self) -> None:
            self.calls = 0

        def predict(self, spectrum, top_k=5):
            self.calls += 1
            return [
                Candidate("CCO", 0.7),
                Candidate("CCCCCCCC", 0.3),  # breaks formula rule
            ]

    plain = _CountingModel()
    wrapped_inner = _CountingModel()
    recorder = RecordingModel(wrapped_inner)

    plain_report = evaluate(plain, records, dataset_name="self")
    wrapped_report = evaluate(recorder, records, dataset_name="self")

    assert wrapped_report.metrics == plain_report.metrics
    assert wrapped_report.strata == plain_report.strata
    assert wrapped_report.model == plain_report.model
    assert wrapped_inner.calls == len(records)
    assert len(recorder.recorded) == len(records)


def test_recording_model_works_without_predict_batch():
    records = [_record("spec-1", "CCO", [3.7, 1.2])]

    class _PredictOnly:
        def describe(self):
            return {"name": "predict_only"}

        def predict(self, spectrum, top_k=5):
            return [Candidate("CCO", 0.8)]

    recorder = RecordingModel(_PredictOnly())
    assert getattr(recorder, "predict_batch", None) is None
    report = evaluate(recorder, records, dataset_name="self")
    assert report.metrics["top1"] == 1.0
    assert len(recorder.recorded) == 1
    assert recorder.recorded[0][0].smiles == "CCO"


def test_run_once_saves_one_line_per_spectrum_and_records_path(tmp_path):
    lp = _make_loop_paths(tmp_path)
    loop = ResearchLoop(_StubResearcher(), lp, LoopConfig(runs=1, trials=1))
    entry = loop.run_once(0)

    assert entry.status == STATUS_SCORED
    assert entry.predictions_path is not None
    pred_file = Path(entry.predictions_path)
    assert pred_file.is_file()
    assert pred_file.parent == tmp_path / "results/predictions"

    # Persisted on the notebook entry as well.
    reloaded_entry = Notebook(lp.notebook).entries()[-1]
    assert reloaded_entry.predictions_path == str(pred_file)

    lines = pred_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    # Never leaks ground truth into the saved predictions file.
    for line in lines:
        raw = json.loads(line)
        assert set(raw.keys()) == {"record_id", "candidates"}

    loaded = load_predictions(pred_file)
    assert list(loaded.keys()) == ["spec-ethanol", "spec-toluene"]
    # For ethanol (C2H6O), CCO and COC pass sanity, CCCCCCCC is filtered out.
    assert [c.smiles for c in loaded["spec-ethanol"]] == ["CCO", "COC"]
    assert loaded["spec-ethanol"][0].probability == pytest.approx(0.6)
    assert loaded["spec-ethanol"][1].probability == pytest.approx(0.25)
    # For toluene (C7H8), all three C2H6O/C8H18 guesses are filtered out -> [].
    assert loaded["spec-toluene"] == []


def test_sanity_filter_off_keeps_unfiltered_guesses(tmp_path):
    lp = _make_loop_paths(tmp_path)
    loop = ResearchLoop(
        _StubResearcher(), lp, LoopConfig(runs=1, trials=1, sanity_filter=False)
    )
    entry = loop.run_once(0)

    loaded = load_predictions(entry.predictions_path)
    assert len(loaded["spec-ethanol"]) == 3
    assert len(loaded["spec-toluene"]) == 3


def test_confirm_also_saves_predictions_for_all_scored_spectra(tmp_path):
    lp = _make_loop_paths(tmp_path)
    loop = ResearchLoop(
        _StubResearcher(), lp, LoopConfig(runs=1, trials=1, search_sample=1)
    )
    sampled = loop.run_once(0)
    assert len(list(iter_predictions(sampled.predictions_path))) == 1

    confirmed = loop.confirm("pred_saver_model")
    assert confirmed.predictions_path is not None
    assert len(list(iter_predictions(confirmed.predictions_path))) == 2


def test_save_predictions_falls_back_to_running_model_directly(tmp_path):
    records = [
        _record("spec-a", "CCO", [3.7, 1.2]),
        _record("spec-b", "Cc1ccccc1", [7.2, 2.3]),
    ]

    class _Simple(BaseModel):
        def predict(self, spectrum, top_k=5):
            return [Candidate("CCO", 0.9)]

    out = save_predictions(tmp_path / "preds.jsonl", records, model=_Simple())
    loaded = load_predictions(out)
    assert [c.smiles for c in loaded["spec-a"]] == ["CCO"]
    assert loaded["spec-b"] == []


def test_a_broken_model_does_not_write_a_predictions_file(tmp_path):
    lp = _make_loop_paths(tmp_path)
    broken_source = (
        PRED_MODEL_SOURCE.replace("pred_saver_model", "broken_pred_model")
        .replace("PredSaverModel", "BrokenPredModel")
        .replace("return normalise(", "raise RuntimeError('boom')\n        return normalise(")
    )

    class _BrokenResearcher:
        name = "stub"

        def propose(self, context: Context) -> Proposal:
            return Proposal(
                hypothesis="crashes during prediction",
                model_name="broken_pred_model",
                code=broken_source,
                niche=("peak_text", "smiles", "rules"),
                researcher=self.name,
            )

    loop = ResearchLoop(_BrokenResearcher(), lp, LoopConfig(runs=1, trials=1))
    entry = loop.run_once(0)
    assert entry.status == "broken"
    assert entry.predictions_path is None
    pred_dir = tmp_path / "results/predictions"
    assert not pred_dir.exists() or not list(pred_dir.glob("*.jsonl"))
