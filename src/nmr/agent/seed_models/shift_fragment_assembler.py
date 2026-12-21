"""Rank the molecules of the right formula by how well their proton
environments explain each peak.

This is a reranker, not a generator: it still chooses among molecules seen in
training, so on the frozen test set it cannot beat zero. It is in the seed bank
because the fragment-shift statistics it learns are what a generative model
needs next — which neighbourhood a proton at 7.2 ppm tends to sit in.

How it works:
  1. From training molecules, learn which small fragment (an atom with its
     neighbourhood, as a SMARTS-free Morgan environment) each proton shift
     tends to belong to, together with how many protons it carries.
  2. For a new spectrum, each peak votes for the fragments whose learned shift
     distribution covers it.
  3. Take the training molecules that contain the most of those voted-for
     fragments and have exactly the right molecular formula. Rank them by how
     well their own predicted peak pattern matches the query.

Its real output is `fragment_shifts`: a shift distribution per proton
environment, which a generative model can score partial structures against.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from rdkit import Chem

from nmr.chem.checkers import canonical_smiles, parse_formula
from nmr.models.base import BaseModel, Candidate, normalise
from nmr.registry import register_model


@register_model("shift_fragment_assembler")
class ShiftFragmentAssembler(BaseModel):
    input_representation = "peak_set"
    output_representation = "smiles"
    family = "fragment_statistics"

    SEARCH_SPACE = {
        "radius": ("categorical", [1, 2]),
        "tolerance": ("float", 0.1, 0.8),
        "temperature": ("log_float", 0.02, 1.0),
    }

    def __init__(self, radius: int = 1, tolerance: float = 0.3,
                 temperature: float = 0.2) -> None:
        self.radius = radius
        self.tolerance = tolerance
        self.temperature = temperature
        # fragment id -> list of shifts seen for its protons
        self.fragment_shifts: dict[int, list[float]] = defaultdict(list)
        self.by_formula: dict[tuple, list[tuple[str, dict[int, int]]]] = defaultdict(list)
        self._buckets: dict[tuple, tuple | None] = {}

    # -- learning ----------------------------------------------------------

    def _proton_environments(self, mol) -> dict[int, int]:
        """fragment id -> how many protons sit on it."""
        from rdkit.Chem import rdMolDescriptors

        counts: dict[int, int] = defaultdict(int)
        invariants = rdMolDescriptors.GetMorganFingerprint(
            mol, self.radius, bitInfo=(info := {})
        )
        del invariants
        atom_to_fragment: dict[int, int] = {}
        for fragment, places in info.items():
            for atom_index, radius in places:
                if radius == self.radius:
                    atom_to_fragment[atom_index] = fragment
        for atom in mol.GetAtoms():
            protons = atom.GetTotalNumHs()
            if not protons:
                continue
            fragment = atom_to_fragment.get(atom.GetIdx())
            if fragment is not None:
                counts[fragment] += protons
        return dict(counts)

    def fit(self, records):
        for record in records:
            smiles = canonical_smiles(record.smiles)
            if smiles is None:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            fragments = self._proton_environments(mol)
            if not fragments:
                continue
            self.by_formula[parse_formula(record.molecular_formula)].append(
                (smiles, fragments)
            )
            # Attribute the spectrum's shifts to fragments in proportion to
            # how many protons each fragment carries. Crude, but it needs no
            # peak-to-atom assignment, which the data does not have.
            shifts = [p.shift for p in record.spectrum.peaks for _ in
                      range(int(p.n_h or 1))]
            if not shifts:
                continue
            total = sum(fragments.values()) or 1
            shifts.sort()
            cursor = 0
            for fragment, protons in sorted(fragments.items(), key=lambda i: -i[1]):
                take = max(1, round(len(shifts) * protons / total))
                for shift in shifts[cursor:cursor + take]:
                    self.fragment_shifts[fragment].append(shift)
                cursor += take
        return self

    # -- prediction ---------------------------------------------------------

    def _bucket(self, formula: tuple):
        """Per formula: the candidates' SMILES and a padded matrix of the mean
        shift of each of their proton environments. Built once, then reused —
        scoring a spectrum is then a handful of numpy operations rather than a
        loop over every candidate."""
        if formula in self._buckets:
            return self._buckets[formula]
        pool = self.by_formula.get(formula)
        if not pool:
            self._buckets[formula] = None
            return None
        means = {
            fragment: sum(shifts) / len(shifts)
            for fragment, shifts in self.fragment_shifts.items()
            if shifts
        }
        rows, smiles_list, protons = [], [], []
        for smiles, fragments in pool:
            values = [means[f] for f in fragments if f in means]
            if not values:
                continue
            rows.append(values)
            smiles_list.append(smiles)
            protons.append(sum(fragments.values()) or 1)
        if not rows:
            self._buckets[formula] = None
            return None
        width = max(len(r) for r in rows)
        # Pad with a shift no peak can be near, so padding never wins the max.
        matrix = np.full((len(rows), width), -999.0, dtype=np.float32)
        for index, row in enumerate(rows):
            matrix[index, : len(row)] = row
        bucket = (smiles_list, matrix, np.asarray(protons, dtype=np.float32))
        self._buckets[formula] = bucket
        return bucket

    def predict(self, spectrum, top_k: int = 5):
        bucket = self._bucket(parse_formula(spectrum.molecular_formula))
        if bucket is None:
            return []
        smiles_list, means, protons = bucket
        totals = np.zeros(len(smiles_list), dtype=np.float32)
        spread = 2.0 * self.tolerance ** 2
        for peak in spectrum.peaks:
            weight = float(peak.n_h or 1.0)
            fit = np.exp(-((means - peak.shift) ** 2) / spread)
            totals += weight * fit.max(axis=1)
        scores = sorted(
            zip(smiles_list, (totals / protons).tolist()), key=lambda item: -item[1]
        )
        best = scores[: top_k * 4]
        values = np.array([s for _, s in best], dtype=np.float64)
        values = np.exp((values - values.max()) / max(self.temperature, 1e-6))
        values /= values.sum()
        return normalise(
            [Candidate(smiles=s, probability=float(p))
             for (s, _), p in zip(best, values)],
            top_k,
        )
