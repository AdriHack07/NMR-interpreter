"""The hard chemistry filter: it must kill nonsense and spare real molecules.

The second half is the half that matters. A filter that removes true answers
costs accuracy directly, so every rule is also checked against molecules that
really are in the frozen test set — the shapes that the first version of each
rule got wrong (tetrazoles, ring sulfones, carboxylate salts, organometallics,
fused terpenoids) are all in here by name.
"""

from __future__ import annotations

import pytest

from nmr.chem import sanity
from nmr.data.schema import Peak, Record, Spectrum
from nmr.eval.evaluate import SCORER_VERSION, evaluate
from nmr.models.base import BaseModel, Candidate


def spectrum(formula: str = "C2H6O", shifts=(1.2, 3.6), n_h=(3.0, 3.0)):
    return Spectrum(
        peaks=tuple(Peak(shift=s, n_h=h) for s, h in zip(shifts, n_h)),
        molecular_formula=formula,
    )


# --------------------------------------------------------------------------
# the rules fire on nonsense
# --------------------------------------------------------------------------


@pytest.mark.parametrize("smiles,rule", [
    ("not a molecule", "unparseable"),
    ("CCC", "wrong_formula"),                      # right elements, wrong count
    ("[CH2]CO", "radical"),
    ("CC[O-]", "net_charge"),
    ("CC[Pb]", "forbidden_element"),
    ("c1ccccc1.c1ccccc1C(=O)O", "disconnected"),
    ("COOOC", "hetero_chain"),
    ("C1CC#CCC1", "strained_ring"),
    ("C1CC2=CCC1C2", "anti_bredt"),
])
def test_nonsense_is_caught(smiles, rule):
    """One rule at a time, so each is shown to catch its own case rather than
    riding on whichever rule happens to run first."""
    verdict = sanity.check(smiles, spectrum(formula="C2H6O"),
                           sanity.rules((rule,)))
    assert not verdict.ok
    assert verdict.rule == rule, verdict.reason


def test_a_molecule_with_no_protons_is_caught():
    verdict = sanity.check("ClC(Cl)(Cl)Cl", spectrum(formula="CCl4"))
    assert not verdict.ok
    assert verdict.rule == "no_protons"


def test_a_saturated_molecule_cannot_explain_an_aromatic_signal():
    aromatic = spectrum(formula="C7H8", shifts=(7.2, 2.3), n_h=(5.0, 3.0))
    assert not sanity.check("CCCCCCC", aromatic).ok
    assert sanity.check("Cc1ccccc1", aromatic).ok


# --------------------------------------------------------------------------
# the rules spare real molecules
# --------------------------------------------------------------------------


@pytest.mark.parametrize("smiles", [
    # tetrazole: four nitrogens in a row, and real
    "Brc1cc(Br)c2nnnn2c1",
    # a ring sulfone: two double bonds on one ring atom, and real
    "O=C1CN2C(=Nc3ccccc3S2(=O)=O)N1",
    # a carboxylate, charge and all, as the dataset stores it
    "CC(C)c1ccc2c(c1)C(=O)CC1C(C)(C(=O)[O-])CCCC21C",
    # a salt: two fragments, one of them a counter-ion
    "CCC[n+]1ccn(C[C@@H](O)CC)c1.[Br-]",
    # a fused terpenoid with a double bond at a ring fusion: not Bredt's rule
    "C=C1C(=O)O[C@@H]2[C@H]1CCC(C)=C1[C@@H]3O[C@@](C)([C@H]3O)[C@@H]12",
])
def test_real_molecules_survive(smiles):
    """Every one of these is in the frozen test set, and every one was deleted
    by the first version of one of the rules."""
    from nmr.chem.checkers import molecular_formula

    verdict = sanity.check(
        smiles,
        spectrum(formula=molecular_formula(smiles), shifts=(7.0, 2.0),
                 n_h=(1.0, 1.0)),
    )
    assert verdict.ok, f"{verdict.rule}: {verdict.reason}"


def test_the_elements_a_formula_asks_for_are_allowed_whatever_they_are():
    """NMRShiftDB2 has tin, arsenic and cobalt compounds in it, so an
    organic-only whitelist would delete real molecules. The formula decides."""
    tin = sanity.rules(("forbidden_element",))
    assert sanity.check("C[Sn](C)(C)C", spectrum(formula="C4H12Sn"), tin).ok
    assert not sanity.check("C[Sn](C)(C)C", spectrum(formula="C4H12"), tin).ok


def test_the_charge_on_a_formula_is_read_correctly():
    # The digits before the sign belong to the last element, not to the charge:
    # C20H25O3- is one minus, and reading it as three deleted 583 real
    # molecules out of the frozen test set.
    assert sanity.formula_charge("C20H25O3-") == -1
    assert sanity.formula_charge("C23H22IN+2") == 2
    assert sanity.formula_charge("C2H6O") == 0
    assert sanity.formula_charge(None) is None


def test_integration_and_environment_rules_are_off_by_default():
    # Measured on the frozen test set: the true molecule passes
    # integration_mismatch only 61% of the time, so it cannot be a filter.
    for name in ("integration_mismatch", "too_few_environments"):
        assert name not in sanity.DEFAULT_RULE_NAMES
        assert sanity.RULES_BY_NAME[name].note, "say why it is off"


# --------------------------------------------------------------------------
# the filter, and the scorer that uses it
# --------------------------------------------------------------------------


def test_filter_counts_what_it_removed():
    kept, removed = sanity.filter_candidates(
        [Candidate("CCO", 0.5), Candidate("CCCO", 0.3),
         Candidate("nonsense", 0.2)],
        spectrum(),
    )
    assert [c.smiles for c in kept] == ["CCO"]
    assert dict(removed) == {"wrong_formula": 1, "unparseable": 1}


def test_rules_text_states_every_rule_that_is_applied():
    text = sanity.rules_text()
    for rule in sanity.DEFAULT_RULES:
        assert rule.description.split(",")[0][:30] in text
    # and says what is deliberately not enforced, so the researcher does not
    # chase a number that has a ceiling
    assert "integration_mismatch" in text


def test_unknown_rule_names_are_refused():
    with pytest.raises(ValueError):
        sanity.rules(("no_such_rule",))


class _Dreamer(BaseModel):
    """Answers with one real molecule and four impossible ones."""

    name = "dreamer"

    def predict(self, spectrum, top_k=5):
        return [
            Candidate("CCO", 0.4),
            Candidate("C[O-]", 0.2),
            Candidate("COOOC", 0.2),
            Candidate("C1CC#CCC1", 0.1),
            Candidate("completely invalid", 0.1),
        ]


def _records(n: int = 4):
    return [
        Record(record_id=str(i), source="test", smiles="CCO",
               spectrum=spectrum(), simulated=False, inchikey=None)
        for i in range(n)
    ]


def test_the_scorer_deletes_impossible_candidates_and_says_so():
    records = _records()
    report = evaluate(_Dreamer(), records, dataset_name="t")
    metrics = report.metrics
    assert metrics["scorer_version"] == SCORER_VERSION == 3
    assert metrics["sanity_filter"] is True
    # one of five survives
    assert metrics["sane_candidate_rate"] == pytest.approx(0.2)
    assert metrics["filtered_candidates"] == 4 * len(records)
    # Every one of them for a different reason, each named.
    assert set(metrics["filter_reasons"]) == {
        "wrong_formula", "unparseable"}
    assert metrics["filter_reasons"]["wrong_formula"] == 3 * len(records)
    # and the one that survives is the right answer, so it still scores
    assert metrics["top1"] == 1.0


def test_the_filter_can_be_switched_off_for_an_a_b():
    records = _records()
    off = evaluate(_Dreamer(), records, dataset_name="t", sanity_filter=False)
    assert off.metrics["sanity_filter"] is False
    assert off.metrics["filtered_candidates"] == 0
    # unfiltered, the nonsense occupies four of the five places
    assert off.metrics["valid_smiles"] < 1.0


def test_the_integration_ceiling_is_reported_next_to_the_metric():
    records = _records()
    metrics = evaluate(_Dreamer(), records, dataset_name="t").metrics
    assert "integration_consistent_ceiling" in metrics
    # these spectra report 6 H for ethanol, so the true molecule passes
    assert metrics["integration_consistent_ceiling"] == 1.0


def test_the_objective_uses_the_sane_rate_when_the_filter_was_on():
    from nmr.agent.tuning import objective_value

    filtered = {"top5_2d": 0.1, "mean_best_of_5_tanimoto_answered": 1.0,
                "coverage": 1.0, "sanity_filter": True,
                "sane_candidate_rate": 0.5, "formula_match": 1.0}
    assert objective_value(filtered) == pytest.approx(0.1 + 0.001 * 0.5)
    unfiltered = dict(filtered, sanity_filter=False, formula_match=0.5,
                      sane_candidate_rate=1.0)
    assert objective_value(unfiltered) == pytest.approx(0.1 + 0.001 * 0.5)
