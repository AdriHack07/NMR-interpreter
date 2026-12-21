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

    report = evaluate(Wrong(), BANK, dataset_name="self")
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

    report = evaluate(Overconfident(), BANK, dataset_name="self")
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
