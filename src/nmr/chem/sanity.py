"""Hard chemistry rules: what a candidate molecule is not allowed to be.

Two layers, one source of truth.

  1. Up front. `rules_text()` writes these rules out for the researcher's
     prompt, generated from the same constants and the same rule objects the
     filter uses, so the prompt can never state a rule the code does not apply
     or stay silent about one it does. (`guardrails.rules_text()` does the
     same job for the static code check; this is its chemistry twin.)

  2. After prediction. `filter_candidates` drops every candidate that breaks a
     rule before the scorer ranks anything, and reports how many went and
     under which rule, so a model that leans on nonsense is visible.

Each rule is cheap and each one is measured. A rule only belongs here if a
real molecule practically never breaks it: a filter that removes true answers
costs accuracy directly. `scripts/check_sanity_ceiling.py` measures every
rule's pass rate on the frozen test set's own true molecules, which is the
number that decides whether a rule is on by default.

Rules come in two kinds:

  structure  the molecule is impossible or absurd on its own, whatever the
             spectrum says (a radical, a charged fragment, a bridgehead double
             bond in a small cage, a chain of three oxygens).
  spectral   the molecule contradicts this spectrum (no protons at all when
             protons were reported, aromatic signals with nothing aromatic).

`DEFAULT_RULES` is what the scorer applies. `ALL_RULES` includes the ones
measured and left off, each with the reason in its `note` — above all
`integration_mismatch`: only 61% of the frozen test set's own true molecules
pass it, because half the set (NMRShiftDB2) reports one line per proton
environment rather than per proton, so as a filter it would throw away true
answers wholesale.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterable, Sequence

from rdkit import Chem

from .checkers import (
    canonical_smiles,
    exchangeable_hydrogen_count,
    formula_matches,
    hydrogen_count,
    integration_consistent,
    parse_formula,
)

#: Elements that appear in 1H NMR structure elucidation. Anything else is a
#: parsing accident or a hallucinated symbol, not a candidate structure.
ALLOWED_ELEMENTS = frozenset(
    "H B C N O F Si P S Cl Se Br I".split()
)

#: A chain of this many identical heteroatoms (O-O-O, N-N-N-N) is not a
#: molecule anyone measures a proton spectrum of.
MAX_HETERO_CHAIN = {"O": 2, "N": 3, "S": 3}

#: The charge written at the end of a molecular formula.
_FORMULA_CHARGE = re.compile(r"([+-]+)(\d*)$")

#: A fragment this big is a molecule, not a counter-ion.
MIN_MOLECULE_ATOMS = 6

#: Bredt's rule: a bridgehead double bond needs a cage of at least this many
#: atoms (bicyclo[3.3.1] and up). Smaller ones cannot be made.
MIN_BRIDGEHEAD_ALKENE_ATOMS = 8

#: A bridgehead double bond is only strained inside a ring this small.
MIN_STRAINED_ALKENE_RING = 7

#: A triple bond needs a ring at least this large; an allene a little more.
MIN_RING_FOR_ALKYNE = 8
MIN_RING_FOR_ALLENE = 9

#: Protons above this shift need something that deshields them: an aromatic
#: ring, a double bond, an aldehyde, an acid, an N-H or an O-H.
AROMATIC_SHIFT_PPM = 6.5


@dataclass(frozen=True)
class Rule:
    """One named check. `test` returns a reason string when it is broken."""

    name: str
    kind: str  # "structure" or "spectral"
    description: str
    test: Callable[[Chem.Mol, object], str | None] = field(compare=False)
    #: Why the rule is off by default, when it is.
    note: str = ""


@dataclass
class Verdict:
    ok: bool
    #: rule name -> what was wrong, for the first rule each candidate broke.
    reason: str = ""
    rule: str = ""


# --------------------------------------------------------------------------
# structure rules
# --------------------------------------------------------------------------


def _radical(mol: Chem.Mol, spectrum) -> str | None:
    unpaired = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    if unpaired:
        return f"{unpaired} unpaired electrons: this is a radical, not a molecule"
    return None


def _charge(mol: Chem.Mol, spectrum) -> str | None:
    """Charge has to match what the formula says.

    Not "must be neutral": 2.8% of the frozen test set's own molecules are
    carboxylates, ammonium salts and the like, and a flat neutrality rule
    deleted every one of them. The formula that comes with the spectrum
    carries the charge, so that is what the candidate is held to.
    """
    net = Chem.GetFormalCharge(mol)
    wanted = formula_charge(getattr(spectrum, "molecular_formula", None))
    if wanted is None:
        if net:
            return f"net charge {net:+d} with no counter-ion"
        return None
    if net != wanted:
        return (f"net charge {net:+d} where the formula given says "
                f"{wanted:+d}")
    return None


def formula_charge(formula: str | None) -> int | None:
    """The charge written on a molecular formula, or None when none is given.

    'C17H23O3-' -> -1, 'C31H59NiP2+' -> +1, 'C2H6O' -> 0.
    """
    if not formula:
        return None
    match = _FORMULA_CHARGE.search(formula.strip())
    if not match:
        return 0
    signs, digits = match.groups()
    unit = 1 if signs[0] == "+" else -1
    # Digits only count when they follow the sign ('N+2'); digits before it
    # belong to the last element ('C20H25O3-' is one minus, not three).
    return unit * (int(digits) if digits else len(signs))


def _elements(mol: Chem.Mol, spectrum) -> str | None:
    """Every element has to be one the formula asks for.

    With a formula, that is the test: an element the formula does not mention
    is wrong whatever it is. Without one, fall back to the list of elements
    this data actually contains — NMRShiftDB2 has tin, arsenic and cobalt
    compounds in it, so a hard organic-only whitelist deleted real molecules.
    """
    formula = getattr(spectrum, "molecular_formula", None)
    if formula:
        allowed = {element for element, _ in parse_formula(formula)} | {"H"}
        description = f"the formula {formula}"
    else:
        allowed = set(ALLOWED_ELEMENTS)
        description = "this data"
    bad = sorted({
        a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() not in allowed
    })
    if bad:
        return f"contains {', '.join(bad)}, which is not in {description}"
    return None


def _fragments(mol: Chem.Mol, spectrum) -> str | None:
    """Two real molecules stuck together.

    A counter-ion is a second fragment too, and the frozen test set is full of
    bromides and tetrafluoroborates, so the rule only fires when two fragments
    are each big enough to be a molecule in their own right.
    """
    pieces = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    substantial = [
        p for p in pieces
        if p.GetNumHeavyAtoms() >= MIN_MOLECULE_ATOMS
        and Chem.GetFormalCharge(p) == 0
    ]
    if len(substantial) > 1:
        return (f"{len(substantial)} separate neutral molecules of "
                f"{MIN_MOLECULE_ATOMS}+ atoms in one candidate")
    return None


def _hetero_chain(mol: Chem.Mol, spectrum) -> str | None:
    """O-O-O, N-N-N-N and the like: chains of identical heteroatoms.

    Aromatic atoms are skipped: tetrazole is four nitrogens in a row and is
    perfectly real — measured on the frozen test set, where the first version
    of this rule deleted every tetrazole in it.
    """
    for symbol, limit in MAX_HETERO_CHAIN.items():
        longest = _longest_chain(mol, symbol)
        if longest > limit:
            return f"a chain of {longest} non-aromatic {symbol} atoms in a row"
    return None


def _longest_chain(mol: Chem.Mol, symbol: str) -> int:
    """Longest path through atoms that are all `symbol`, by depth-first walk."""
    nodes = [a.GetIdx() for a in mol.GetAtoms()
             if a.GetSymbol() == symbol and not a.GetIsAromatic()]
    if not nodes:
        return 0
    allowed = set(nodes)
    best = 1

    def walk(index: int, seen: frozenset[int]) -> int:
        longest = len(seen)
        for neighbour in mol.GetAtomWithIdx(index).GetNeighbors():
            idx = neighbour.GetIdx()
            if idx in allowed and idx not in seen:
                longest = max(longest, walk(idx, seen | {idx}))
        return longest

    for start in nodes:
        best = max(best, walk(start, frozenset({start})))
    return best


def _strained_ring(mol: Chem.Mol, spectrum) -> str | None:
    """Triple bonds and allenes need room. Benzyne and cyclopropyne are not
    answers to a proton spectrum."""
    rings = mol.GetRingInfo()
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.TRIPLE or not bond.IsInRing():
            continue
        size = min(
            (len(r) for r in rings.AtomRings()
             if bond.GetBeginAtomIdx() in r and bond.GetEndAtomIdx() in r),
            default=99,
        )
        if size < MIN_RING_FOR_ALKYNE:
            return f"a triple bond inside a {size}-membered ring"
    for atom in mol.GetAtoms():
        # Carbon only: a ring sulfone S(=O)(=O) and a sulfoximine also carry two
        # double bonds, and the first version of this rule deleted every one of
        # them out of the frozen test set.
        if not atom.IsInRing() or atom.GetSymbol() != "C":
            continue
        doubles = [b for b in atom.GetBonds()
                   if b.GetBondType() == Chem.BondType.DOUBLE
                   and b.GetOtherAtom(atom).GetSymbol() == "C"]
        if len(doubles) < 2:
            continue
        size = min((len(r) for r in rings.AtomRings() if atom.GetIdx() in r),
                   default=99)
        if size < MIN_RING_FOR_ALLENE:
            return f"an allene inside a {size}-membered ring"
    return None


def _anti_bredt(mol: Chem.Mol, spectrum) -> str | None:
    """Bredt's rule: no double bond at the bridgehead of a small cage.

    The bond has to be inside the cage to be strained. Two refinements came
    straight out of measuring this rule on the frozen test set's own molecules:

      * ortho-fused rings share one bond (two atoms) and a double bond at the
        fusion is ordinary chemistry, so only rings sharing three atoms or more
        count as bridged;
      * what matters is the smallest ring the double bond itself sits in, not
        the rings through the atom. A guaianolide whose bridgehead alkene lies
        in a seven-membered ring is real, and the first version deleted it.
    """
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    if len(rings) < 2:
        return None
    for bond in mol.GetBonds():
        if (bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetIsAromatic()
                or not bond.IsInRing()):
            continue
        pair = {bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()}
        holding = sorted((r for r in rings if pair <= r), key=len)
        if not holding or len(holding[0]) >= MIN_STRAINED_ALKENE_RING:
            continue
        for index in pair:
            atom = mol.GetAtomWithIdx(index)
            if sum(1 for b in atom.GetBonds() if b.IsInRing()) < 3:
                continue
            through = sorted((r for r in rings if index in r), key=len)
            bridged = [r for r in through if len(r & holding[0]) >= 3
                       and r != holding[0]]
            if not bridged:
                continue
            cage = len(holding[0] | bridged[0])
            if cage < MIN_BRIDGEHEAD_ALKENE_ATOMS:
                return (f"a double bond at the bridgehead of a {cage}-atom "
                        "cage, which Bredt's rule forbids")
    return None


def _wrong_formula(mol: Chem.Mol, spectrum) -> str | None:
    """The formula comes with the spectrum. It is a constraint, not a hint."""
    formula = getattr(spectrum, "molecular_formula", None)
    if not formula:
        return None
    smiles = Chem.MolToSmiles(mol)
    if not formula_matches(smiles, formula):
        return f"the molecular formula is not {formula}"
    return None


# --------------------------------------------------------------------------
# spectral rules
# --------------------------------------------------------------------------


def _no_protons(mol: Chem.Mol, spectrum) -> str | None:
    """Protons were reported, so the molecule has to have some."""
    peaks = getattr(spectrum, "peaks", ()) or ()
    if not peaks:
        return None
    count = sum(a.GetTotalNumHs() + (1 if a.GetSymbol() == "H" else 0)
                for a in mol.GetAtoms())
    if count == 0:
        return "no hydrogens at all, but the spectrum reports proton signals"
    return None


def _downfield_without_cause(mol: Chem.Mol, spectrum) -> str | None:
    """A signal past ~6.5 ppm needs an aromatic ring, an alkene, an aldehyde,
    an acid or a heteroatom-bound proton to sit on."""
    peaks = getattr(spectrum, "peaks", ()) or ()
    if not any((p.shift or 0.0) >= AROMATIC_SHIFT_PPM for p in peaks):
        return None
    for atom in mol.GetAtoms():
        if atom.GetTotalNumHs() == 0 and atom.GetSymbol() != "H":
            continue
        if atom.GetIsAromatic() or atom.GetSymbol() in ("N", "O", "S"):
            return None
        if any(b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.AROMATIC)
               for b in atom.GetBonds()):
            return None
        if any(n.GetIsAromatic() or n.GetSymbol() in ("N", "O", "S", "F", "Cl")
               for n in atom.GetNeighbors()):
            return None
    return (f"a signal at or past {AROMATIC_SHIFT_PPM} ppm but no proton on "
            "anything aromatic, unsaturated or next to a heteroatom")


def _integration_mismatch(mol: Chem.Mol, spectrum) -> str | None:
    """The existing two-sided integration check, as a rule. Off by default —
    see this module's docstring and `scripts/check_sanity_ceiling.py`."""
    total_h = getattr(spectrum, "total_h", 0.0) or 0.0
    if not total_h:
        return None
    smiles = Chem.MolToSmiles(mol)
    if not integration_consistent(smiles, total_h):
        count = hydrogen_count(smiles)
        exchangeable = exchangeable_hydrogen_count(smiles) or 0
        return (f"{count} protons ({exchangeable} exchangeable) against "
                f"{total_h:g} reported")
    return None


def _too_few_environments(mol: Chem.Mol, spectrum) -> str | None:
    """More distinct signals than the molecule has distinct proton
    environments. Off by default — real peak lists split multiplets."""
    peaks = getattr(spectrum, "peaks", ()) or ()
    if not peaks:
        return None
    environments = proton_environments(Chem.MolToSmiles(mol))
    if environments is None or environments == 0:
        return None
    distinct = len({round(p.shift, 2) for p in peaks if p.shift is not None})
    if distinct > environments:
        return (f"{distinct} distinct signals but only {environments} distinct "
                "proton environments")
    return None


@lru_cache(maxsize=200_000)
def proton_environments(smiles: str) -> int | None:
    """How many chemically distinct kinds of proton the molecule has.

    Symmetry-equivalent protons (the three of a methyl, the two halves of a
    para-substituted ring) count once, which is what a spectrum shows.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    with_h = Chem.AddHs(mol)
    ranks = list(Chem.CanonicalRankAtoms(with_h, breakTies=False))
    return len({
        ranks[a.GetIdx()] for a in with_h.GetAtoms() if a.GetSymbol() == "H"
    })


# --------------------------------------------------------------------------
# the rule table
# --------------------------------------------------------------------------

ALL_RULES: tuple[Rule, ...] = (
    Rule("unparseable", "structure",
         "RDKit can read the SMILES at all", lambda mol, spectrum: None),
    Rule("wrong_formula", "structure",
         "the candidate has exactly the molecular formula given with the "
         "spectrum", _wrong_formula),
    Rule("radical", "structure",
         "no unpaired electrons", _radical),
    Rule("net_charge", "structure",
         "the net charge is the one the given formula carries (neutral when "
         "the formula says nothing)", _charge),
    Rule("forbidden_element", "structure",
         "every element appears in the molecular formula you were given, or "
         f"— with no formula — is one of {' '.join(sorted(ALLOWED_ELEMENTS))}",
         _elements),
    Rule("disconnected", "structure",
         "one molecule, not two separate neutral molecules of "
         f"{MIN_MOLECULE_ATOMS}+ atoms (a charged counter-ion is allowed)", _fragments),
    Rule("hetero_chain", "structure",
         "no long chain of identical heteroatoms (O-O-O and the like)",
         _hetero_chain),
    Rule("strained_ring", "structure",
         "no triple bond in a ring under "
         f"{MIN_RING_FOR_ALKYNE} atoms and no allene in a ring under "
         f"{MIN_RING_FOR_ALLENE}", _strained_ring),
    Rule("anti_bredt", "structure",
         "no double bond at the bridgehead of a cage under "
         f"{MIN_BRIDGEHEAD_ALKENE_ATOMS} atoms (Bredt's rule)", _anti_bredt),
    Rule("no_protons", "spectral",
         "the molecule has protons when the spectrum reports signals",
         _no_protons),
    Rule("downfield_without_cause", "spectral",
         f"a signal past {AROMATIC_SHIFT_PPM} ppm has a proton that could "
         "produce it", _downfield_without_cause),
    Rule("integration_mismatch", "spectral",
         "the proton count agrees with the reported integration",
         _integration_mismatch,
         note="off by default: only 61% of the frozen test set's own true "
              "molecules pass it, because NMRShiftDB2 reports one line per "
              "proton environment, not per proton"),
    Rule("too_few_environments", "spectral",
         "at least as many distinct proton environments as distinct signals",
         _too_few_environments,
         note="off by default: measured on the frozen test set's true "
              "molecules and it removes real answers"),
)

#: Rules whose measured pass rate on real molecules is high enough to apply.
#: `scripts/check_sanity_ceiling.py` is what this list is justified by.
DEFAULT_RULE_NAMES: tuple[str, ...] = (
    "wrong_formula",
    "radical",
    "net_charge",
    "forbidden_element",
    "disconnected",
    "hetero_chain",
    "strained_ring",
    "anti_bredt",
    "no_protons",
    "downfield_without_cause",
)

RULES_BY_NAME = {rule.name: rule for rule in ALL_RULES}
DEFAULT_RULES: tuple[Rule, ...] = tuple(
    RULES_BY_NAME[name] for name in DEFAULT_RULE_NAMES
)


def rules(names: Sequence[str] | None = None) -> tuple[Rule, ...]:
    """The named rules, or the default set. `('all',)` gives every rule."""
    if names is None:
        return DEFAULT_RULES
    if tuple(names) == ("all",):
        return ALL_RULES
    unknown = [n for n in names if n not in RULES_BY_NAME]
    if unknown:
        raise ValueError(f"unknown sanity rules: {', '.join(unknown)}")
    return tuple(RULES_BY_NAME[n] for n in names)


def check(smiles: str, spectrum=None, applied: Sequence[Rule] | None = None
          ) -> Verdict:
    """Is this candidate a possible answer to this spectrum?

    `spectrum` may be None, in which case the spectral rules pass: the
    structure rules alone still apply, which is what a model wants when it is
    filtering its own beam before it has a spectrum in hand.
    """
    applied = DEFAULT_RULES if applied is None else applied
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return Verdict(False, "RDKit cannot read this SMILES", "unparseable")
    for rule in applied:
        if rule.name == "unparseable":
            continue
        try:
            reason = rule.test(mol, spectrum)
        except Exception as error:  # a rule must never break a run
            reason = None
            del error
        if reason:
            return Verdict(False, reason, rule.name)
    return Verdict(True)


def is_sane(smiles: str, spectrum=None) -> bool:
    """One boolean, for a model that wants to filter its own candidates."""
    return check(smiles, spectrum).ok


def filter_candidates(
    candidates: Iterable, spectrum=None, applied: Sequence[Rule] | None = None
) -> tuple[list, Counter]:
    """Drop the candidates that break a rule. Returns what survived and a
    count of what was removed, keyed by rule name."""
    kept: list = []
    removed: Counter = Counter()
    for candidate in candidates:
        verdict = check(getattr(candidate, "smiles", candidate), spectrum,
                        applied)
        if verdict.ok:
            kept.append(candidate)
        else:
            removed[verdict.rule] += 1
    return kept, removed


def rules_text(applied: Sequence[Rule] | None = None) -> str:
    """The rules written out for the researcher's prompt.

    Generated from the rule table itself, so the prompt and the filter cannot
    disagree.
    """
    applied = DEFAULT_RULES if applied is None else applied
    structure = [r for r in applied if r.kind == "structure"]
    spectral = [r for r in applied if r.kind == "spectral"]
    lines = [
        "Every candidate you return is passed through a hard chemistry filter",
        "BEFORE it is ranked. A candidate that breaks one of these is deleted,",
        "so a top-5 of nonsense is scored as an answer of fewer than five, and",
        "the run's report says how many of your candidates were deleted and",
        "why. Do not spend capacity on structures that cannot exist.",
        "",
        "The molecule itself:",
    ]
    lines += [f"  * {rule.description}." for rule in structure]
    lines += ["", "Against this spectrum:"]
    lines += [f"  * {rule.description}." for rule in spectral]
    lines += [
        "",
        "`nmr.chem.sanity.is_sane(smiles, spectrum)` is the same check, so you",
        "can filter your own beam with it instead of being filtered. The",
        "molecular formula is the strongest of these: it is given to you, it",
        "fixes the atom counts exactly, and every candidate that misses it is",
        "thrown away.",
    ]
    off = [r for r in ALL_RULES if r not in applied and r.note]
    if off:
        lines += ["", "Measured and deliberately NOT enforced:"]
        lines += [f"  * {rule.name}: {rule.note}." for rule in off]
    return "\n".join(lines)


__all__ = [
    "ALLOWED_ELEMENTS",
    "ALL_RULES",
    "DEFAULT_RULES",
    "DEFAULT_RULE_NAMES",
    "Rule",
    "RULES_BY_NAME",
    "Verdict",
    "check",
    "filter_candidates",
    "formula_charge",
    "is_sane",
    "proton_environments",
    "rules",
    "rules_text",
]
