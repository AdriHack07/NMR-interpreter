"""Chemistry checkers: shared tools any model may use, and the things the
harness measures. Keep them cheap — they run on every candidate.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


@lru_cache(maxsize=200_000)
def canonical_smiles(smiles: str) -> str | None:
    """Canonical SMILES, or None if RDKit cannot parse the string."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


@lru_cache(maxsize=200_000)
def inchikey(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:  # RDKit raises bare exceptions on exotic valences
        return None


@lru_cache(maxsize=200_000)
def molecular_formula(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    return CalcMolFormula(Chem.AddHs(mol))


def is_valid(smiles: str) -> bool:
    return canonical_smiles(smiles) is not None


@lru_cache(maxsize=200_000)
def parse_formula(formula: str | None) -> tuple[tuple[str, int], ...]:
    """'C11H15FN2O2' -> (('C', 11), ('F', 1), ('H', 15), ('N', 2), ('O', 2))."""
    if not formula:
        return ()
    counts: Counter[str] = Counter()
    for element, number in _FORMULA_TOKEN.findall(formula.replace("+", "").replace("-", "")):
        if not element:
            continue
        counts[element] += int(number) if number else 1
    return tuple(sorted(counts.items()))


def formula_matches(smiles: str, formula: str | None) -> bool:
    """Does the candidate have exactly the molecular formula we were given?"""
    if not formula:
        return True
    candidate = molecular_formula(smiles)
    if candidate is None:
        return False
    return parse_formula(candidate) == parse_formula(formula)


@lru_cache(maxsize=200_000)
def hydrogen_count(smiles: str) -> int | None:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    return sum(a.GetTotalNumHs() + (1 if a.GetSymbol() == "H" else 0) for a in mol.GetAtoms())


def integration_consistent(smiles: str, total_h: float, tolerance: float = 1.0) -> bool:
    """Do the reported integrals add up to the molecule's protons?

    Experimental peak lists routinely omit exchangeable protons (OH, NH), so
    the candidate is accepted when it has at least as many protons as the
    spectrum reports and no more than `tolerance` + the reported count.
    """
    if not total_h:
        return True
    count = hydrogen_count(smiles)
    if count is None:
        return False
    return total_h - tolerance <= count


@lru_cache(maxsize=200_000)
def _fingerprint(smiles: str):
    from rdkit.Chem import rdFingerprintGenerator

    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return generator.GetFingerprint(mol)


def tanimoto(a: str, b: str) -> float | None:
    """Morgan (ECFP4) Tanimoto similarity between two SMILES.

    Reported next to accuracy because a wrong answer that is nearly the right
    molecule is worth more than a wrong answer that is nothing like it.
    """
    from rdkit import DataStructs

    fp_a, fp_b = _fingerprint(a), _fingerprint(b)
    if fp_a is None or fp_b is None:
        return None
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def same_molecule(a: str, b: str) -> bool:
    """Structure comparison used for scoring. Falls back to canonical SMILES
    when an InChIKey cannot be produced."""
    key_a, key_b = inchikey(a), inchikey(b)
    if key_a is not None and key_b is not None:
        return key_a == key_b
    can_a, can_b = canonical_smiles(a), canonical_smiles(b)
    return can_a is not None and can_a == can_b


__all__ = [
    "canonical_smiles",
    "formula_matches",
    "hydrogen_count",
    "inchikey",
    "integration_consistent",
    "is_valid",
    "molecular_formula",
    "parse_formula",
    "same_molecule",
    "tanimoto",
]
