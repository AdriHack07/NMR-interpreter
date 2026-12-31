"""Pooling several readings of the same spectrum into one list of five.

The decoder's beam is a narrow thing: it commits to the first few atoms early
and every one of its five answers tends to share them. Two cheap sources of a
second opinion, neither of which needs another trained model:

  * **several checkpoints.** Epoch 3 and epoch 4 of the same run disagree on
    different spectra, and a molecule both of them put in their list is more
    likely to be right than one either put first.
  * **test-time degradation.** The same spectrum read again with its coupling
    constants and integrations removed is a genuinely different question, and
    the answer often differs — especially on the measured half of the test
    set, where those fields were never there to begin with.

A candidate's score is the sum of the probability it was given across the
readings, so agreement counts for more than any single reading's confidence.
This is the single-model version of the "pool the models' guesses" idea in
`BACKLOG.md`: it needs no change to the scorer and no saved predictions,
because the pooling happens inside one model.
"""

from __future__ import annotations

import random
from typing import Iterable, Sequence

from ...data.schema import Record, Spectrum
from ...registry import register_model
from ..base import BaseModel, Candidate
from .features import degrade
from .peakformer import PeakFormerModel
from .rerank import rescore


@register_model("peakformer_pooled")
class PooledPeakFormer(BaseModel):
    """Several readings of one spectrum, pooled by agreement."""

    input_representation = "peak_set"
    output_representation = "smiles_formula_masked"
    family = "seq2seq_constrained_pooled"

    SEARCH_SPACE = {
        "beam_size": ("int", 8, 48),
        "stripped_view": ("bool",),
        "region_weight": ("categorical", [0.0, 1.0, 2.0, 4.0]),
    }

    def __init__(self, checkpoints: str = "results/peakformer.pt",
                 beam_size: int = 24, stripped_view: bool = True,
                 region_weight: float = 2.0, environment_weight: float = 0.5,
                 confidence: float = 0.9, pool: int = 20):
        #: comma-separated, so the harness can pass it as one hyperparameter
        self.checkpoints = [p for p in str(checkpoints).split(",") if p]
        self.beam_size = int(beam_size)
        self.stripped_view = bool(stripped_view)
        self.region_weight = float(region_weight)
        self.environment_weight = float(environment_weight)
        self.confidence = float(confidence)
        self.pool = int(pool)
        self.members: list[PeakFormerModel] = []

    def fit(self, records: Iterable[Record]) -> "PooledPeakFormer":
        self.members = []
        for path in self.checkpoints:
            member = PeakFormerModel(
                checkpoint_path=path, beam_size=self.beam_size,
                pool=self.pool, region_weight=0.0, environment_weight=0.0,
            )
            member.load()
            self.members.append(member)
        return self

    def _views(self, spectrum: Spectrum) -> list[Spectrum]:
        views = [spectrum]
        if self.stripped_view:
            has_extra = any(p.j_values or p.multiplicity or p.n_h is not None
                            for p in spectrum.peaks)
            if has_extra:
                views.append(degrade(spectrum, random.Random(0), drop_j=1.0,
                                     drop_nh=1.0, merge=0.0, jitter=0.0))
        return views

    def predict(self, spectrum: Spectrum, top_k: int = 5) -> Sequence[Candidate]:
        if not self.members:
            self.fit([])
        totals: dict[str, float] = {}
        for member in self.members:
            for view in self._views(spectrum):
                for candidate in member.predict(view, top_k=self.pool):
                    totals[candidate.smiles] = (totals.get(candidate.smiles, 0.0)
                                                + candidate.probability)
        if not totals:
            return []
        readings = max(1, len(self.members) * len(self._views(spectrum)))
        pooled = [(smiles, total / readings) for smiles, total in totals.items()]
        # rescore expects log-probability-like numbers; the pooled share is
        # already a probability, so penalties are applied to its logarithm.
        import math

        scored = rescore([(s, math.log(max(p, 1e-9))) for s, p in pooled],
                         spectrum, region_weight=self.region_weight,
                         environment_weight=self.environment_weight)[:top_k]
        weights = [math.exp(lp) for _, lp in scored]
        total = sum(weights) or 1.0
        return [Candidate(smiles=s, probability=w / total * self.confidence)
                for (s, _), w in zip(scored, weights)]


__all__ = ["PooledPeakFormer"]
