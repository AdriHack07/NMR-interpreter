"""The model contract.

Everything a model is allowed to assume:
  * `fit` is given an iterable of training `Record`s (it may ignore them).
  * `predict` is given one `Spectrum` and returns up to `top_k` candidates,
    each a SMILES string with a probability. Probabilities should sum to at
    most 1 — the leftover mass is read as "none of the above".

Everything inside the model is free: representation, architecture, search.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence, runtime_checkable

from ..data.schema import Record, Spectrum


@dataclass(frozen=True)
class Candidate:
    smiles: str
    probability: float


@runtime_checkable
class Model(Protocol):
    name: str
    # Which representations this model used, for the leaderboard's niche grid.
    input_representation: str
    output_representation: str
    family: str

    def fit(self, records: Iterable[Record]) -> "Model":
        ...

    def predict(self, spectrum: Spectrum, top_k: int = 5) -> Sequence[Candidate]:
        ...


class BaseModel:
    """Convenience base class. Subclasses override `fit` and `predict`."""

    name = "base"
    input_representation = "peak_set"
    output_representation = "smiles"
    family = "unspecified"
    #: Optional hyperparameter search space for the inner tuning loop.
    SEARCH_SPACE: dict[str, tuple] | None = None

    def fit(self, records: Iterable[Record]) -> "BaseModel":  # pragma: no cover
        return self

    def predict(self, spectrum: Spectrum, top_k: int = 5) -> Sequence[Candidate]:
        raise NotImplementedError

    def predict_batch(
        self, spectra: Sequence[Spectrum], top_k: int = 5
    ) -> list[Sequence[Candidate]]:
        """Models that batch efficiently should override this."""
        return [self.predict(s, top_k=top_k) for s in spectra]

    def describe(self) -> dict[str, str]:
        return {
            "name": self.name,
            "input_representation": self.input_representation,
            "output_representation": self.output_representation,
            "family": self.family,
            "class": type(self).__name__,
        }


def normalise(candidates: Sequence[Candidate], top_k: int) -> list[Candidate]:
    """Deduplicate by molecule, keep the best `top_k`, clip probabilities.

    Probabilities are clamped into [0, 1] one by one before the total is
    checked: a candidate returned with probability 1.01 used to fall outside
    every calibration bin and score a perfect calibration error.

    The scorer calls this on whatever a model returns, so a model that ignores
    `top_k` or hands back unclipped numbers is scored as if it had not.
    """
    from ..chem.checkers import canonical_smiles

    best: dict[str, float] = {}
    for candidate in candidates:
        key = canonical_smiles(candidate.smiles) or candidate.smiles
        probability = float(candidate.probability)
        if probability != probability:  # NaN
            probability = 0.0
        probability = min(1.0, max(0.0, probability))
        best[key] = max(best.get(key, 0.0), probability)
    ranked = sorted(best.items(), key=lambda item: -item[1])[:top_k]
    total = sum(p for _, p in ranked)
    if total > 1.0:
        ranked = [(s, p / total) for s, p in ranked]
    return [Candidate(smiles=s, probability=p) for s, p in ranked]


__all__ = ["BaseModel", "Candidate", "Model", "normalise"]
