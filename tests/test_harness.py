"""Tests for the fixed parts: the schema, the representations, the checkers
and the scorer. If one of these fails, no result in the leaderboard can be
trusted.

Run with: pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.chem.checkers import (  # noqa: E402
    formula_matches,
    integration_consistent,
    is_valid,
    molecular_formula,
    same_molecule,
    tanimoto,
)
from nmr.data.schema import Peak, Record, Spectrum, row_to_record, record_to_row  # noqa: E402
from nmr.data.sources import parse_shift_text  # noqa: E402
from nmr.eval.evaluate import evaluate  # noqa: E402
from nmr.models.base import Candidate, normalise  # noqa: E402
from nmr.models.baselines import FormulaPriorModel, PeakRetrievalModel  # noqa: E402
from nmr.representations.inputs import INPUT_REPRESENTATIONS, get_input  # noqa: E402
from nmr.representations.outputs import OUTPUT_REPRESENTATIONS, get_output  # noqa: E402


def make_record(smiles: str, shifts: list[tuple[float, float]], rid: str = "x") -> Record:
    peaks = tuple(Peak(shift=s, n_h=n, multiplicity="s") for s, n in shifts)
    return Record(
        record_id=rid,
        source="test",
        smiles=smiles,
        simulated=False,
        spectrum=Spectrum(peaks=peaks, molecular_formula=molecular_formula(smiles)),
    )


ETHANOL = make_record("CCO", [(3.7, 2), (1.2, 3), (2.6, 1)], "ethanol")
TOLUENE = make_record("Cc1ccccc1", [(7.2, 5), (2.3, 3)], "toluene")
ACETONE = make_record("CC(C)=O", [(2.1, 6)], "acetone")
BANK = [ETHANOL, TOLUENE, ACETONE]


# --- schema ---------------------------------------------------------------

def test_record_round_trips_through_a_row():
    restored = row_to_record(record_to_row(ETHANOL))
    assert restored.smiles == ETHANOL.smiles
    assert restored.spectrum.peaks == ETHANOL.spectrum.peaks
    assert restored.molecular_formula == "C2H6O"


def test_total_h_sums_the_integrations():
    assert ETHANOL.spectrum.total_h == 6


# --- checkers ---------------------------------------------------------------

def test_validity_and_formula_checks():
    assert is_valid("CCO")
    assert not is_valid("C(C")
    assert formula_matches("CCO", "C2H6O")
    assert not formula_matches("CCC", "C2H6O")


def test_formula_match_ignores_atom_order():
    assert formula_matches("c1ccccc1C", "C7H8")
    assert formula_matches("c1ccccc1C", "H8C7")


def test_same_molecule_sees_through_smiles_spelling():
    assert same_molecule("c1ccccc1C", "Cc1ccccc1")
    assert not same_molecule("CCO", "CCC")


def test_integration_check_allows_missing_exchangeable_protons():
    # An OH proton is often not reported; 5 of ethanol's 6 protons is fine.
    assert integration_consistent("CCO", 5)
    assert not integration_consistent("C", 12)


def test_tanimoto_is_one_for_the_same_molecule():
    assert tanimoto("Cc1ccccc1", "c1ccccc1C") == pytest.approx(1.0)
    assert 0.0 < tanimoto("CCO", "CCCO") < 1.0


# --- representations ---------------------------------------------------------

def test_every_input_representation_accepts_a_spectrum():
    for name in INPUT_REPRESENTATIONS:
        value = get_input(name)(ETHANOL.spectrum)
        assert value is not None


def test_peak_text_is_readable():
    text = get_input("peak_text")(ETHANOL.spectrum)
    assert "3.70" in text and "C2H6O" in text


def test_peak_set_has_one_row_per_peak():
    matrix = get_input("peak_set")(ETHANOL.spectrum)
    assert matrix.shape[0] == 3


def test_grids_put_intensity_in_the_right_place():
    grid = get_input("binned_grid")(ACETONE.spectrum)
    assert grid.sum() == pytest.approx(6.0)
    assert grid.argmax() == int((2.1 + 2.0) / 16.0 * 800)


def test_every_output_representation_round_trips():
    for name in OUTPUT_REPRESENTATIONS:
        representation = get_output(name)
        encoded = representation.encode("Cc1ccccc1")
        assert encoded, name
        assert same_molecule(representation.decode(encoded), "Cc1ccccc1"), name


# --- model contract ----------------------------------------------------------

def test_normalise_deduplicates_and_caps_probability():
    candidates = normalise(
        [
            Candidate("c1ccccc1C", 0.5),
            Candidate("Cc1ccccc1", 0.3),  # the same molecule, written differently
            Candidate("CCO", 0.9),
        ],
        top_k=5,
    )
    assert len(candidates) == 2
    assert sum(c.probability for c in candidates) <= 1.0 + 1e-6


def test_models_return_at_most_five_candidates():
    for model in (FormulaPriorModel().fit(BANK), PeakRetrievalModel().fit(BANK)):
        candidates = model.predict(TOLUENE.spectrum, top_k=5)
        assert len(candidates) <= 5
        assert all(0.0 <= c.probability <= 1.0 for c in candidates)


# --- scorer -------------------------------------------------------------------

def test_retrieval_finds_a_spectrum_that_is_in_its_bank():
    """The end-to-end check: if the answer is in the training bank, the scorer
    must report top-1. A failure here means the pipeline is broken, not that
    the model is weak."""
    model = PeakRetrievalModel().fit(BANK)
    report = evaluate(model, BANK, dataset_name="self")
    assert report.metrics["top1"] == 1.0
    assert report.metrics["valid_smiles"] == 1.0
    assert report.metrics["formula_match"] == 1.0
    assert report.metrics["mean_top1_tanimoto"] == pytest.approx(1.0)


def test_scorer_reports_zero_when_every_answer_is_wrong():
    class Wrong:
        name = "wrong"
        input_representation = "none"
        output_representation = "smiles"

        def describe(self):
            return {"name": self.name}

        def predict(self, spectrum, top_k=5):
            return [Candidate("CCCCCCCC", 1.0)]

    # The filter is off here on purpose: the point is what the scorer measures
    # when a wrong-formula candidate is left in place. With it on, the
    # candidate is deleted instead, which the sanity tests cover.
    report = evaluate(Wrong(), BANK, dataset_name="self", sanity_filter=False)
    assert report.metrics["top5"] == 0.0
    assert report.metrics["formula_match"] == 0.0
    assert report.metrics["valid_smiles"] == 1.0


def test_calibration_error_punishes_overconfidence():
    class Overconfident:
        name = "overconfident"
        input_representation = "none"
        output_representation = "smiles"

        def describe(self):
            return {"name": self.name}

        def predict(self, spectrum, top_k=5):
            return [Candidate("CCCCCCCC", 1.0)]

    report = evaluate(Overconfident(), BANK, dataset_name="self",
                      sanity_filter=False)
    assert report.metrics["ece"] == pytest.approx(1.0)


# --- raw-text parsing ---------------------------------------------------------

def test_shift_text_parsing():
    peaks = parse_shift_text(
        "1.55 (d, 3H, J = 6.7 Hz), 2.29 (s, 3H), 2.37-2.79 (2 m, 4 H), 4.55 (m, 1H)"
    )
    assert len(peaks) == 4
    assert peaks[0].shift == pytest.approx(1.55)
    assert peaks[0].multiplicity == "d"
    assert peaks[0].n_h == 3
    assert peaks[0].j_values == (6.7,)
    assert peaks[2].shift == pytest.approx((2.37 + 2.79) / 2)
    assert peaks[2].n_h == 4


# --- scorer v2: what a model can no longer buy --------------------------------

class _Answers:
    """A model that returns whatever it is handed, however rude."""

    input_representation = "none"
    output_representation = "smiles"
    family = "adversarial"

    def __init__(self, candidates, name="adversarial"):
        self._candidates = candidates
        self.name = name

    def describe(self):
        return {"name": self.name}

    def predict(self, spectrum, top_k=5):
        return list(self._candidates)


def test_a_hundred_candidates_are_scored_as_five():
    """v1 took the best of however many SMILES a model returned, so similarity
    could be raised by returning a hundred of them."""
    wide = [Candidate("CCO", 0.01)] + [
        Candidate(smiles, 0.01)
        for smiles in ("CCC", "CCCC", "CCCCC", "CCCCCC", "CCCCCCC", "CCCCCCCC")
    ] * 15
    # "CCO" is last, so a scorer that honours top_k cannot see it.
    report = evaluate(_Answers(list(reversed(wide))), [ETHANOL],
                      dataset_name="self")
    assert report.metrics["top5"] == 0.0
    assert report.metrics["mean_best_of_5_tanimoto"] < 0.5


def test_a_probability_above_one_cannot_escape_the_calibration_bins():
    """1.01 used to fall outside every bin and score a perfect ECE."""
    report = evaluate(_Answers([Candidate("CCCCCCCC", 1.01)]), BANK,
                      dataset_name="self", sanity_filter=False)
    assert report.metrics["mean_top1_probability"] == pytest.approx(1.0)
    assert report.metrics["ece"] == pytest.approx(1.0)
    assert report.metrics["brier"] == pytest.approx(1.0)


def test_abstaining_shows_up_as_coverage_not_as_perfect_calibration():
    silent = evaluate(_Answers([]), BANK, dataset_name="self")
    assert silent.metrics["coverage"] == 0.0
    assert silent.metrics["top5"] == 0.0
    # Nothing was answered, so there is nothing to be calibrated about; the
    # abstention is visible in coverage instead of hidden in a zero ECE.
    assert silent.metrics["ece"] == 0.0
    assert silent.metrics["mean_best_of_5_tanimoto_answered"] == 0.0


def test_the_objective_does_not_reward_similarity_bought_by_losing_the_formula():
    """The best score so far came from dropping formula_match to 0.55."""
    from nmr.agent.tuning import objective_value

    honest = {"top5_2d": 0.0, "formula_match": 1.0, "coverage": 1.0,
              "mean_best_of_5_tanimoto_answered": 0.27}
    analogues = {"top5_2d": 0.0, "formula_match": 0.55, "coverage": 1.0,
                 "mean_best_of_5_tanimoto_answered": 0.375}
    assert objective_value(honest) > objective_value(analogues)
    # And a real hit still beats any amount of similarity.
    assert objective_value({"top5_2d": 0.001}) > objective_value(honest)


def test_integration_consistency_is_bounded_on_both_sides():
    # C50H102 used to pass on almost every spectrum.
    assert not integration_consistent("CCCCCCCCCCCCCCCCCCCC", 6)
    assert integration_consistent("CCO", 5)  # the OH proton was not reported
    assert integration_consistent("CCO", 6)
    assert not integration_consistent("C", 12)


def test_the_right_connectivity_with_the_wrong_enantiomer_is_scored_as_such():
    """1H NMR in an achiral solvent cannot tell the enantiomers apart, so the
    2D numbers credit the answer and the strict numbers do not."""
    chiral = make_record("C[C@H](O)CC", [(3.8, 1), (1.2, 3)], "butanol")
    mirrored = _Answers([Candidate("C[C@@H](O)CC", 0.9)])
    report = evaluate(mirrored, [chiral], dataset_name="self")
    assert report.metrics["top1"] == 0.0
    assert report.metrics["top1_2d"] == 1.0
    assert report.metrics["top5_2d"] == 1.0


def test_novelty_separates_a_retriever_from_a_generator():
    from nmr.eval.evaluate import training_skeletons

    known = training_skeletons(BANK)
    retriever = evaluate(_Answers([Candidate("CCO", 0.5)]), BANK,
                         dataset_name="self", known_skeletons=known)
    assert retriever.metrics["novel_candidate_rate"] == 0.0
    generator = evaluate(_Answers([Candidate("CCCCCCCC", 0.5)]), BANK,
                         dataset_name="self", known_skeletons=known,
                         sanity_filter=False)
    assert generator.metrics["novel_candidate_rate"] == 1.0


def test_scores_are_reported_by_source_and_by_molecule_size():
    model = PeakRetrievalModel().fit(BANK)
    report = evaluate(model, BANK, dataset_name="self")
    assert report.metrics["scorer_version"] == 3
    assert report.strata["source"]["test"]["n_spectra"] == 3
    assert report.strata["source"]["test"]["top5_2d"] == 1.0
    assert "<=10" in report.strata["heavy_atoms"]


# --------------------------------------------------------------------------
# The harness inbox: changes Adrien asked for, shown as faults to cite
# --------------------------------------------------------------------------

def _entry(**kw):
    """A minimal scored entry, so the digest has a window to describe."""
    from nmr.agent.notebook import Entry

    fields = dict(
        run_id="20261225-000000",
        model_name="m",
        hypothesis="h",
        status="scored",
        niche=("peak_set", "smiles", "transformer"),
        test_metrics={"top5_2d": 0.2},
    )
    fields.update(kw)
    return Entry(**fields)


def test_harness_asks_come_first_and_get_ids():
    from nmr.agent import history

    found = history.faults(
        [_entry(status="broken", error="boom")],
        harness_asks=[("Save the guesses", "one line per spectrum")],
    )
    assert found[0].fault_id == "F1"
    assert found[0].kind == "asked for and not built yet"
    assert "Save the guesses" in found[0].detail
    assert [f.fault_id for f in found] == [f"F{i}" for i in range(1, len(found) + 1)]


def test_an_ask_is_a_fault_even_with_an_empty_notebook():
    from nmr.agent import history

    text, found = history.digest([], harness_asks=[("Do a thing", "because")])
    assert len(found) == 1
    assert "Do a thing" in text
    assert found[0].fault_id == "F1"
    assert history.digest([])[1] == []


def test_harness_run_reads_the_harness_inbox(tmp_path):
    from nmr.agent import meta

    (tmp_path / "ideas").mkdir()
    (tmp_path / "ideas/harness-inbox.md").write_text(
        "## [ ] Save the guesses\n\nOne line per spectrum.\n"
        "\n## [x] Already applied\n\nNot shown.\n"
    )
    (tmp_path / "results").mkdir()
    paths = meta.default_harness_paths(tmp_path)
    assert paths.harness_inbox == tmp_path / "ideas/harness-inbox.md"

    text, found = meta.HarnessRun(None, tmp_path, paths).digest()
    assert "Save the guesses" in text
    assert "Already applied" not in text
    assert found[0].kind == "asked for and not built yet"


def test_the_brief_tells_the_researcher_what_an_ask_is():
    from nmr.agent import meta

    assert "asked for and not built yet" in meta.HARNESS_BRIEF
