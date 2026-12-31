"""Re-ranking the beam with chemistry the decoder does not see.

The decoder ranks its five answers by its own log-probability, which knows
nothing about whether the candidate's protons could actually have produced the
measured peak list. Two checks are nearly free and are not part of the
chemistry filter (which only deletes the impossible, never re-orders the
possible):

  * **region counts.** A 1H spectrum splits cleanly into regions whose
    occupancy is dictated by structure: above 6.5 ppm is aromatic and
    aldehydic, 4.5-6.5 ppm is olefinic and acetal, and below that is
    aliphatic. Counting the protons the candidate would put in each region and
    comparing with the integration actually measured catches a candidate with
    one aromatic ring too many, which log-probability often does not.
  * **signal count.** The number of distinct proton environments in the
    candidate, from RDKit's symmetry classes, against the number of lines
    reported. Reported lines are merged and split in ways no rule can predict,
    so this is a soft penalty on a big mismatch, not a filter.

Both are compared as a fraction of the total so that a large molecule is not
penalised simply for being large. The weights are tuned on a slice of the
training data, never on the frozen test set.
"""

from __future__ import annotations

import math
from functools import lru_cache

AROMATIC_MIN = 6.5
OLEFINIC_MIN = 4.5


@lru_cache(maxsize=200_000)
def proton_regions(smiles: str) -> tuple[int, int, int] | None:
    """(aromatic-ish, olefinic-ish, aliphatic) proton counts for a molecule.

    Counted from the structure, not predicted: a hydrogen on an aromatic
    carbon or on an aldehyde carbon is "aromatic-ish", one on a non-aromatic
    sp2 carbon or on an acetal carbon is "olefinic-ish", everything else is
    aliphatic. Hydrogens on N and O are left out of all three: where they
    appear depends on the solvent and on exchange, so counting them adds noise.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    aromatic = olefinic = aliphatic = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            continue
        heavy = atom.GetNeighbors()[0] if atom.GetDegree() else None
        if heavy is None or heavy.GetAtomicNum() in (7, 8, 16):
            continue
        if heavy.GetIsAromatic():
            aromatic += 1
            continue
        if heavy.GetAtomicNum() == 6:
            # aldehyde / formyl proton sits with the aromatics
            doubly_bonded_o = any(
                bond.GetBondTypeAsDouble() == 2.0
                and bond.GetOtherAtom(heavy).GetAtomicNum() == 8
                for bond in heavy.GetBonds()
            )
            if doubly_bonded_o:
                aromatic += 1
                continue
            if str(heavy.GetHybridization()) == "SP2":
                olefinic += 1
                continue
            oxygens = sum(1 for n in heavy.GetNeighbors()
                          if n.GetAtomicNum() in (8, 7))
            if oxygens >= 2:
                olefinic += 1
                continue
        aliphatic += 1
    return aromatic, olefinic, aliphatic


@lru_cache(maxsize=200_000)
def environment_count(smiles: str) -> int | None:
    """How many distinct proton environments the candidate has."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    classes = {ranks[atom.GetIdx()] for atom in mol.GetAtoms()
               if atom.GetAtomicNum() == 1}
    return len(classes)


def measured_regions(spectrum) -> tuple[float, float, float] | None:
    """The same three counts, read off the measured integrations.

    None when the spectrum carries no integration at all, which is most of
    NMRShiftDB2 — there the region term is simply not used.
    """
    if not spectrum.peaks or all(p.n_h is None for p in spectrum.peaks):
        return None
    aromatic = olefinic = aliphatic = 0.0
    for peak in spectrum.peaks:
        n_h = float(peak.n_h or 0.0)
        if peak.shift >= AROMATIC_MIN:
            aromatic += n_h
        elif peak.shift >= OLEFINIC_MIN:
            olefinic += n_h
        else:
            aliphatic += n_h
    return aromatic, olefinic, aliphatic


def region_penalty(smiles: str, spectrum) -> float:
    """0 when the candidate's regions match what was measured, up to ~1 when
    they do not. The exchangeable protons are excluded on both sides by
    comparing only the aromatic and olefinic counts against their measured
    totals, scaled by the number of protons in the formula."""
    measured = measured_regions(spectrum)
    predicted = proton_regions(smiles)
    if measured is None or predicted is None:
        return 0.0
    total = max(sum(measured), 1.0)
    diff = abs(predicted[0] - measured[0]) + abs(predicted[1] - measured[1])
    return min(diff / total, 1.0)


def environment_penalty(smiles: str, spectrum) -> float:
    predicted = environment_count(smiles)
    if predicted is None or not spectrum.peaks:
        return 0.0
    reported = len(spectrum.peaks)
    return min(abs(predicted - reported) / max(reported, 1), 1.0)


def rescore(candidates, spectrum, region_weight: float = 2.0,
            environment_weight: float = 0.5):
    """`candidates` is a list of `(smiles, logprob)`; returns it re-ordered.

    The penalties are added to the log-probability, so a weight of 2.0 means a
    candidate whose aromatic count is wrong by all of its protons is worth
    e^-2 of what the decoder thought.
    """
    scored = []
    for smiles, logprob in candidates:
        penalty = (region_weight * region_penalty(smiles, spectrum)
                   + environment_weight * environment_penalty(smiles, spectrum))
        scored.append((smiles, logprob - penalty))
    scored.sort(key=lambda item: -item[1])
    return scored


def softmax(values, temperature: float = 1.0):
    if not values:
        return []
    scaled = [v / max(temperature, 1e-3) for v in values]
    top = max(scaled)
    weights = [math.exp(v - top) for v in scaled]
    total = sum(weights)
    return [w / total for w in weights]


__all__ = ["environment_count", "environment_penalty", "measured_regions",
           "proton_regions", "region_penalty", "rescore", "softmax"]
