"""Tests for pooling saved per-spectrum guesses across multiple models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent.ensemble import (  # noqa: E402
    PoolConfig,
    PooledPredictionsModel,
    pool_prediction_files,
    pool_prediction_maps,
    pool_spectrum,
    select_notebook_entries,
)
from nmr.agent.loop import LoopConfig, LoopPaths, ResearchLoop  # noqa: E402
from nmr.agent.notebook import (  # noqa: E402
    Entry,
    IncomparableScorerError,
    Notebook,
    STATUS_SCORED,
)
from nmr.agent.predictions import load_predictions, save_predictions  # noqa: E402
from nmr.agent.researcher import ScriptedResearcher  # noqa: E402
from nmr.chem.checkers import molecular_formula  # noqa: E402
from nmr.data.schema import Peak, Record, Spectrum, records_to_frame  # noqa: E402
from nmr.eval.evaluate import SCORER_VERSION  # noqa: E402
from nmr.models.base import Candidate  # noqa: E402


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


def _make_loop_paths(tmp_path: Path, records: list[Record]) -> LoopPaths:
    frame = records_to_frame(records)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # Keep training molecules distinct from evaluation molecules.
    train_frame = records_to_frame([_record("train-1", "C", [0.2])])
    train_frame.to_parquet(data_dir / "train.parquet", index=False)
    frame.to_parquet(data_dir / "val.parquet", index=False)
    frame.to_parquet(data_dir / "eval_set.parquet", index=False)
    return LoopPaths(
        train=data_dir / "train.parquet",
        validation=data_dir / "val.parquet",
        test=data_dir / "eval_set.parquet",
        notebook=tmp_path / "results/notebook.jsonl",
        leaderboard=tmp_path / "results/leaderboard.jsonl",
        inbox=tmp_path / "inbox.md",
        reports=tmp_path / "reports",
    )


# -- core arithmetic --------------------------------------------------------


def test_consensus_of_three_models_beats_single_overconfident_top1():
    # Molecule B ("COC") appears at ranks 3, 4, 5 across three models, while
    # molecule A ("CCO") is only proposed by one model at rank 1 with p=0.95.
    m1 = [
        Candidate("CCO", 0.95),
        Candidate("CC=O", 0.02),
        Candidate("COC", 0.01),
    ]
    m2 = [
        Candidate("CCC", 0.50),
        Candidate("CCCC", 0.20),
        Candidate("CCCCC", 0.10),
        Candidate("COC", 0.08),
    ]
    m3 = [
        Candidate("c1ccccc1", 0.40),
        Candidate("Cc1ccccc1", 0.25),
        Candidate("CCc1ccccc1", 0.15),
        Candidate("CCCc1ccccc1", 0.10),
        Candidate("COC", 0.05),
    ]

    pooled = pool_spectrum([m1, m2, m3])
    assert len(pooled) == 5
    assert pooled[0].smiles == "COC"
    assert sum(c.probability for c in pooled) <= 1.0 + 1e-9
    assert all(0.0 <= c.probability <= 1.0 for c in pooled)


def test_higher_rank_breaks_ties_among_equal_model_agreement():
    # Both CCO and COC are proposed by two models; CCO is ranked higher (1, 2)
    # than COC (4, 5).
    m1 = [
        Candidate("CCO", 0.4),
        Candidate("CCC", 0.2),
        Candidate("CCCC", 0.15),
        Candidate("COC", 0.1),
    ]
    m2 = [
        Candidate("CCCCC", 0.35),
        Candidate("CCO", 0.25),
        Candidate("CCCCCC", 0.15),
        Candidate("CCCCCCC", 0.1),
        Candidate("COC", 0.08),
    ]

    pooled = pool_spectrum([m1, m2])
    assert pooled[0].smiles == "CCO"
    assert pooled[1].smiles == "COC"


def test_groups_enantiomers_by_2d_skeleton_without_double_counting_one_model():
    # Model 1 proposes both enantiomers of 2-butanol; that must count as ONE
    # vote from model 1, not two. Model 2 proposes one enantiomer, so 2-butanol
    # gets 2 votes total. Model 1 and 2 disagree on the distractor.
    r_butanol = "CC[C@H](C)O"
    s_butanol = "CC[C@@H](C)O"

    # Single model emitting both enantiomers must NOT outrank a molecule agreed
    # on by two distinct models.
    m1 = [Candidate(r_butanol, 0.5), Candidate(s_butanol, 0.4), Candidate("CCCCO", 0.05)]
    m2 = [Candidate("CCCCO", 0.3), Candidate("CC(C)CO", 0.2)]
    pooled_no_fake = pool_spectrum([m1, m2])
    assert pooled_no_fake[0].smiles == "CCCCO"

    # Two models proposing opposite enantiomers of 2-butanol DO agree on the
    # 2D skeleton and boost 2-butanol to #1.
    m_a = [Candidate("CCCCO", 0.8), Candidate(r_butanol, 0.15)]
    m_b = [Candidate("CC(C)CO", 0.8), Candidate(s_butanol, 0.15)]
    pooled_agreed = pool_spectrum([m_a, m_b])
    assert pooled_agreed[0].smiles in (r_butanol, s_butanol)

    # With by_skeleton=False, opposite enantiomers stay separate.
    pooled_strict = pool_spectrum(
        [m_a, m_b], config=PoolConfig(by_skeleton=False)
    )
    assert pooled_strict[0].smiles in ("CCCCO", "CC(C)CO")


def test_custom_weights_and_abstentions():
    m1 = [Candidate("CCO", 0.9)]
    m2 = [Candidate("COC", 0.9)]
    pooled = pool_spectrum([m1, m2], weights=[3.0, 1.0])
    assert pooled[0].smiles == "CCO"

    assert pool_spectrum([[], []]) == []

    with pytest.raises(ValueError, match="expected 2 model weights"):
        pool_spectrum([m1, m2], weights=[1.0])
    with pytest.raises(ValueError, match="non-negative"):
        pool_spectrum([m1, m2], weights=[-1.0, 1.0])


# -- file I/O and alignment -------------------------------------------------


def test_pool_prediction_files_roundtrip_and_alignment(tmp_path):
    r1 = _record("s1", "CCO", [3.7, 1.2])
    r2 = _record("s2", "COC", [3.3])
    r3 = _record("s3", "CCCO", [3.6, 1.6, 0.9])

    f1 = save_predictions(
        tmp_path / "m1.jsonl",
        [r1, r2, r3],
        [
            [Candidate("COC", 0.7), Candidate("CCO", 0.2)],
            [Candidate("CCO", 0.6), Candidate("COC", 0.3)],
            [Candidate("CCCO", 0.8)],
        ],
    )
    f2 = save_predictions(
        tmp_path / "m2.jsonl",
        [r1, r2],
        [
            [Candidate("CCO", 0.9)],
            [Candidate("COC", 0.8)],
        ],
    )

    out_path = tmp_path / "pooled.jsonl"
    pooled, stats, written = pool_prediction_files([f1, f2], output_path=out_path)
    assert written == out_path
    assert list(pooled.keys()) == ["s1", "s2"]
    assert stats.n_models == 2
    assert stats.n_spectra == 2
    assert stats.agreed_top1 == 2
    assert stats.top1_agreement_rate == pytest.approx(1.0)
    assert pooled["s1"][0].smiles == "CCO"
    assert pooled["s2"][0].smiles == "COC"

    # Saved file matches predictions.py format and contains no ground truth.
    reloaded = load_predictions(out_path)
    assert [c.smiles for c in reloaded["s1"]] == [c.smiles for c in pooled["s1"]]
    for line in out_path.read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line).keys()) == {"record_id", "candidates"}

    # Union mode keeps spectra present in only one file.
    pooled_union, stats_union, _ = pool_prediction_files([f1, f2], align="union")
    assert list(pooled_union.keys()) == ["s1", "s2", "s3"]
    assert stats_union.n_spectra == 3

    # Disjoint files fail cleanly in intersection mode.
    f3 = save_predictions(tmp_path / "m3.jsonl", [r3], [[Candidate("CCCO", 0.8)]])
    with pytest.raises(ValueError, match="no spectra in common"):
        pool_prediction_files([f2, f3])

    with pytest.raises(ValueError, match="at least two"):
        pool_prediction_files([f1])


# -- notebook selection & end-to-end scoring --------------------------------


def test_loop_pool_beats_every_individual_model_and_records_entry(tmp_path):
    # Three C4H10O isomers as our evaluation set.
    records = [
        _record("iso-1", "CCCCO", [3.6, 1.5, 1.4, 0.9]),
        _record("iso-2", "CC(C)CO", [3.4, 1.8, 0.9]),
        _record("iso-3", "CCC(C)O", [3.7, 1.5, 1.2, 0.9]),
    ]
    lp = _make_loop_paths(tmp_path, records)
    preds_dir = tmp_path / "results/predictions"

    # Each individual model gets only 1/3 right at rank 1, putting the other
    # true molecules lower down while disagreeing on distractors.
    # For every spectrum, at least two models agree on the true isomer.
    p1 = save_predictions(
        preds_dir / "r1-model_a.jsonl",
        records,
        [
            [Candidate("CCCCO", 0.6), Candidate("CCOC", 0.3)],
            [Candidate("CC(C)(C)O", 0.6), Candidate("CC(C)CO", 0.3)],
            [Candidate("CCCOC", 0.6), Candidate("CCC(C)O", 0.3)],
        ],
    )
    p2 = save_predictions(
        preds_dir / "r2-model_b.jsonl",
        records,
        [
            [Candidate("CCOC", 0.7), Candidate("CCCCO", 0.2)],
            [Candidate("CC(C)CO", 0.6), Candidate("CCOCC", 0.3)],
            [Candidate("CC(C)OC", 0.6), Candidate("CCC(C)O", 0.3)],
        ],
    )
    p3 = save_predictions(
        preds_dir / "r3-model_c.jsonl",
        records,
        [
            [Candidate("CC(C)OC", 0.6), Candidate("CCCCO", 0.2)],
            [Candidate("CCCOC", 0.6), Candidate("CC(C)CO", 0.2)],
            [Candidate("CCC(C)O", 0.6), Candidate("CCOCC", 0.2)],
        ],
    )

    nb = Notebook(lp.notebook)
    for rid, name, ppath in (
        ("r1", "model_a", p1),
        ("r2", "model_b", p2),
        ("r3", "model_c", p3),
    ):
        nb.append(
            Entry(
                run_id=rid,
                hypothesis=f"base {name}",
                model_name=name,
                status=STATUS_SCORED,
                niche=("peak_set", "smiles", "generative"),
                predictions_path=str(ppath),
                test_metrics={
                    "scorer_version": SCORER_VERSION,
                    "top1_2d": 1 / 3,
                    "top5_2d": 1.0,
                    "coverage": 1.0,
                    "sane_candidate_rate": 1.0,
                    "sanity_filter": True,
                },
                test_spectra=3,
                confirmed=True,
            )
        )

    loop = ResearchLoop(ScriptedResearcher(), lp, LoopConfig())
    written, stats, entry = loop.pool(top_n=3, name="consensus_three")

    assert written.is_file()
    assert stats.n_models == 3
    assert stats.n_spectra == 3
    assert entry is not None
    assert entry.status == STATUS_SCORED
    assert entry.confirmed is True
    assert entry.niche == ("pooled_predictions", "smiles", "ensemble")
    assert entry.predictions_path == str(written)
    # Every single spectrum now gets the true molecule at rank 1!
    assert entry.test_metrics["top1_2d"] == pytest.approx(1.0)
    assert entry.test_metrics["top5_2d"] == pytest.approx(1.0)
    assert entry.test_metrics["scorer_version"] == SCORER_VERSION

    # Recorded on both notebook and leaderboard because all 3 spectra were covered.
    assert Notebook(lp.notebook).entries()[-1].model_name == "consensus_three"
    lb_lines = lp.leaderboard.read_text(encoding="utf-8").splitlines()
    assert len(lb_lines) == 1
    assert json.loads(lb_lines[0])["name"] == "consensus_three"


def test_loop_pool_no_score_needs_no_parquet_files(tmp_path):
    r1 = _record("s1", "CCO", [3.7, 1.2])
    f1 = save_predictions(tmp_path / "a.jsonl", [r1], [[Candidate("CCO", 0.7)]])
    f2 = save_predictions(tmp_path / "b.jsonl", [r1], [[Candidate("CCO", 0.5)]])

    lp = LoopPaths(
        train=tmp_path / "missing_train.parquet",
        validation=tmp_path / "missing_val.parquet",
        test=tmp_path / "missing_eval.parquet",
        notebook=tmp_path / "results/notebook.jsonl",
        leaderboard=tmp_path / "results/leaderboard.jsonl",
        inbox=tmp_path / "inbox.md",
        reports=tmp_path / "reports",
    )
    loop = ResearchLoop(ScriptedResearcher(), lp, LoopConfig())
    written, stats, entry = loop.pool([f1, f2], score=False)
    assert entry is None
    assert written.is_file()
    assert stats.n_spectra == 1
    assert load_predictions(written)["s1"][0].smiles == "CCO"


def test_select_notebook_entries_skips_ensembles_and_old_scorers(tmp_path):
    r1 = _record("s1", "CCO", [3.7, 1.2])
    p_old = save_predictions(tmp_path / "old.jsonl", [r1], [[Candidate("CCO", 0.5)]])
    p_a = save_predictions(tmp_path / "a.jsonl", [r1], [[Candidate("CCO", 0.6)]])
    p_b = save_predictions(tmp_path / "b.jsonl", [r1], [[Candidate("COC", 0.6)]])
    p_ens = save_predictions(tmp_path / "ens.jsonl", [r1], [[Candidate("CCO", 0.7)]])

    nb = Notebook(tmp_path / "notebook.jsonl")
    nb.append(
        Entry(
            run_id="r0",
            hypothesis="old scorer",
            model_name="old_model",
            status=STATUS_SCORED,
            niche=("peak_set", "smiles", "rules"),
            predictions_path=str(p_old),
            test_metrics={"scorer_version": SCORER_VERSION - 1, "top5_2d": 0.9},
        )
    )
    nb.append(
        Entry(
            run_id="r1",
            hypothesis="model a",
            model_name="model_a",
            status=STATUS_SCORED,
            niche=("peak_set", "smiles", "gnn"),
            predictions_path=str(p_a),
            test_metrics={"scorer_version": SCORER_VERSION, "top5_2d": 0.2},
        )
    )
    nb.append(
        Entry(
            run_id="r2",
            hypothesis="model b",
            model_name="model_b",
            status=STATUS_SCORED,
            niche=("binned_grid", "smiles", "transformer"),
            predictions_path=str(p_b),
            test_metrics={"scorer_version": SCORER_VERSION, "top5_2d": 0.15},
        )
    )
    nb.append(
        Entry(
            run_id="r3",
            hypothesis="previous ensemble",
            model_name="prev_pool",
            status=STATUS_SCORED,
            niche=("pooled_predictions", "smiles", "ensemble"),
            predictions_path=str(p_ens),
            test_metrics={"scorer_version": SCORER_VERSION, "top5_2d": 0.5},
        )
    )

    chosen = select_notebook_entries(nb, top_n=4)
    assert [e.model_name for e in chosen] == ["model_a", "model_b"]

    with pytest.raises(IncomparableScorerError):
        select_notebook_entries(nb, model_names=["old_model", "model_a"])


def test_cli_pool_no_score_runs_offline(tmp_path):
    r1 = _record("s1", "CCO", [3.7, 1.2])
    f1 = save_predictions(
        tmp_path / "m1.jsonl", [r1], [[Candidate("COC", 0.7), Candidate("CCO", 0.2)]]
    )
    f2 = save_predictions(
        tmp_path / "m2.jsonl", [r1], [[Candidate("CCO", 0.6)]]
    )
    out = tmp_path / "cli_pooled.jsonl"

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_agent_cli", ROOT / "scripts/run_agent.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rc = module.main(
        ["--pool", str(f1), str(f2), "--no-pool-score", "--pool-out", str(out)]
    )
    assert rc == 0
    assert out.is_file()
    assert load_predictions(out)["s1"][0].smiles == "CCO"


def test_sample_pool_stays_off_leaderboard_and_pooled_model_ignores_smiles(tmp_path):
    records = [
        _record("iso-1", "CCCCO", [3.6, 1.5, 1.4, 0.9]),
        _record("iso-2", "CC(C)CO", [3.4, 1.8, 0.9]),
    ]
    lp = _make_loop_paths(tmp_path, records)
    # Both saved files cover only 1 of the 2 evaluation spectra (a sample).
    f1 = save_predictions(
        tmp_path / "s1_a.jsonl", [records[0]], [[Candidate("CCCCO", 0.6)]]
    )
    f2 = save_predictions(
        tmp_path / "s1_b.jsonl", [records[0]], [[Candidate("CCCCO", 0.5)]]
    )

    pooled_map, stats = pool_prediction_maps(
        [load_predictions(f1), load_predictions(f2)]
    )
    model = PooledPredictionsModel(pooled_map, [records[0]], name="sample_pool")
    assert model.predict(records[0].spectrum)[0].smiles == "CCCCO"
    assert model.predict(records[1].spectrum) == []
    assert stats.agreed_top1 == 1

    loop = ResearchLoop(ScriptedResearcher(), lp, LoopConfig())
    _written, _stats, entry = loop.pool([f1, f2], name="sample_pool")
    assert entry is not None
    assert entry.confirmed is False
    assert entry.test_spectra == 1
    assert not lp.leaderboard.exists()
