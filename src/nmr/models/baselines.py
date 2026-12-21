"""Reference models. Neither is clever — they exist so every later model has
a number to beat, and so the harness is exercised end to end.

  * `FormulaPriorModel` — ignores the spectrum, answers with the most common
    molecules that have the right formula. The floor.
  * `PeakRetrievalModel` — nearest neighbour over binned peak lists,
    restricted to candidates with the right molecular formula.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Sequence

import numpy as np

from ..chem.checkers import canonical_smiles, formula_matches, parse_formula
from ..data.schema import Record, Spectrum
from ..registry import register_model
from .base import BaseModel, Candidate, normalise

PPM_MIN, PPM_MAX = -2.0, 14.0


def _binned(spectrum: Spectrum, n_bins: int, use_integration: bool) -> np.ndarray:
    vector = np.zeros(n_bins, dtype=np.float32)
    span = PPM_MAX - PPM_MIN
    for peak in spectrum.peaks:
        position = (peak.shift - PPM_MIN) / span
        if not 0.0 <= position < 1.0:
            continue
        index = int(position * n_bins)
        weight = float(peak.n_h or 1.0) if use_integration else 1.0
        vector[index] += weight
    return vector


def _smooth(matrix: np.ndarray, width: int) -> np.ndarray:
    """Spread each bin into its neighbours so near-misses still match."""
    if width <= 0:
        return matrix
    kernel = np.ones(2 * width + 1, dtype=np.float32)
    kernel /= kernel.sum()
    padded = np.pad(matrix, ((0, 0), (width, width)), mode="constant")
    out = np.empty_like(matrix)
    for i in range(matrix.shape[0]):
        out[i] = np.convolve(padded[i], kernel, mode="valid")
    return out


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


@register_model("formula_prior")
class FormulaPriorModel(BaseModel):
    """The floor: the most frequent training molecules with the right formula."""

    input_representation = "none"
    output_representation = "smiles"
    family = "prior"

    def __init__(self) -> None:
        self.by_formula: dict[tuple, Counter] = defaultdict(Counter)
        self.overall: Counter = Counter()

    def fit(self, records: Iterable[Record]) -> "FormulaPriorModel":
        for record in records:
            smiles = canonical_smiles(record.smiles)
            if smiles is None:
                continue
            self.overall[smiles] += 1
            self.by_formula[parse_formula(record.molecular_formula)][smiles] += 1
        return self

    def predict(self, spectrum: Spectrum, top_k: int = 5) -> Sequence[Candidate]:
        counter = self.by_formula.get(parse_formula(spectrum.molecular_formula))
        if not counter:
            counter = self.overall
        total = sum(counter.values()) or 1
        return normalise(
            [
                Candidate(smiles=s, probability=count / total)
                for s, count in counter.most_common(top_k)
            ],
            top_k,
        )


@register_model("peak_retrieval")
class PeakRetrievalModel(BaseModel):
    """Nearest neighbour over binned 1H peak lists.

    The spectrum is binned onto a fixed ppm grid, smoothed so that a small
    shift difference still matches, and compared by cosine similarity against
    every training spectrum with the same molecular formula. Similarities are
    turned into probabilities with a softmax.

    Hyperparameters (the inner Optuna loop tunes these):
        n_bins, smoothing, temperature, use_integration, formula_filter
    """

    input_representation = "binned_grid"
    output_representation = "smiles"
    family = "retrieval"

    SEARCH_SPACE = {
        "n_bins": ("categorical", [160, 320, 640, 800]),
        "smoothing": ("categorical", [0, 1, 2, 4]),
        "temperature": ("log_float", 0.005, 0.5),
        "use_integration": ("bool",),
    }

    def __init__(
        self,
        n_bins: int = 320,
        smoothing: int = 1,
        temperature: float = 0.05,
        use_integration: bool = True,
        formula_filter: bool = True,
    ) -> None:
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.temperature = temperature
        self.use_integration = use_integration
        self.formula_filter = formula_filter
        self._matrix: np.ndarray | None = None
        self._smiles: list[str] = []
        self._rows_by_formula: dict[tuple, list[int]] = defaultdict(list)

    def fit(self, records: Iterable[Record]) -> "PeakRetrievalModel":
        vectors: list[np.ndarray] = []
        for record in records:
            smiles = canonical_smiles(record.smiles)
            if smiles is None or not record.spectrum.peaks:
                continue
            vectors.append(_binned(record.spectrum, self.n_bins, self.use_integration))
            self._rows_by_formula[parse_formula(record.molecular_formula)].append(
                len(self._smiles)
            )
            self._smiles.append(smiles)
        if not vectors:
            self._matrix = np.zeros((0, self.n_bins), dtype=np.float32)
            return self
        matrix = _smooth(np.vstack(vectors), self.smoothing)
        self._matrix = _normalise_rows(matrix)
        return self

    def predict(self, spectrum: Spectrum, top_k: int = 5) -> Sequence[Candidate]:
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []
        query = _smooth(
            _binned(spectrum, self.n_bins, self.use_integration)[None, :],
            self.smoothing,
        )
        query = _normalise_rows(query)[0]

        rows = None
        if self.formula_filter and spectrum.molecular_formula:
            rows = self._rows_by_formula.get(parse_formula(spectrum.molecular_formula))
            if not rows:
                rows = None  # formula unseen in training: fall back to all rows
        bank = self._matrix if rows is None else self._matrix[rows]
        similarity = bank @ query

        # Keep a few extra, because duplicates collapse in `normalise`.
        take = min(len(similarity), top_k * 4)
        best = np.argpartition(-similarity, take - 1)[:take]
        best = best[np.argsort(-similarity[best])]

        scores = similarity[best] / max(self.temperature, 1e-6)
        scores = np.exp(scores - scores.max())
        scores /= scores.sum()

        candidates = []
        for rank, index in enumerate(best):
            row = index if rows is None else rows[index]
            candidate = self._smiles[row]
            if self.formula_filter and spectrum.molecular_formula and rows is None:
                if not formula_matches(candidate, spectrum.molecular_formula):
                    continue
            candidates.append(Candidate(smiles=candidate, probability=float(scores[rank])))
        return normalise(candidates, top_k)


#: Kept for convenience; the registry in nmr.registry is the real list.
MODELS = {
    "formula_prior": FormulaPriorModel,
    "peak_retrieval": PeakRetrievalModel,
}

__all__ = ["MODELS", "FormulaPriorModel", "PeakRetrievalModel"]
