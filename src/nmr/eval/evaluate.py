"""The fixed scorer. Every model is judged by this file and nothing else.

Metrics
  top1, top3, top5          share of spectra whose true molecule is in the
                            first 1 / 3 / 5 candidates
  valid_smiles              share of returned candidates RDKit can parse
  formula_match             share of candidates with the given formula
  integration_consistent    share of candidates whose proton count is at least
                            the reported integration
  ece                       expected calibration error of the top-1
                            probability (10 bins)
  mean_top1_probability     average confidence in the first candidate
  mean_top1_tanimoto        how close the first candidate is to the true
                            molecule (ECFP4 Tanimoto), and the same for the
                            best of the five
  coverage                  share of spectra the model answered at all
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence

from ..chem.checkers import (
    formula_matches,
    integration_consistent,
    is_valid,
    same_molecule,
    tanimoto,
)
from ..data.schema import Record
from ..models.base import Candidate

TOP_K = 5


@dataclass
class Report:
    model: dict
    dataset: dict
    metrics: dict
    runtime_seconds: float

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, sort_keys=True)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n")
        return path


def _expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], bins: int = 10
) -> float:
    if not confidences:
        return 0.0
    total = len(confidences)
    error = 0.0
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        chosen = [
            (c, k)
            for c, k in zip(confidences, correct)
            if (low < c <= high) or (b == 0 and c <= 0.0)
        ]
        if not chosen:
            continue
        mean_confidence = sum(c for c, _ in chosen) / len(chosen)
        accuracy = sum(1 for _, k in chosen if k) / len(chosen)
        error += len(chosen) / total * abs(mean_confidence - accuracy)
    return error


def evaluate(
    model,
    records: Sequence[Record],
    top_k: int = TOP_K,
    dataset_name: str = "unnamed",
    progress_every: int = 0,
) -> Report:
    """Score a model on a list of records. The model is never told the answer."""
    started = time.time()

    hits = {1: 0, 3: 0, 5: 0}
    answered = 0
    candidate_count = 0
    valid = 0
    formula_ok = 0
    integration_ok = 0
    confidences: list[float] = []
    correct_top1: list[bool] = []
    top1_similarity: list[float] = []
    best_similarity: list[float] = []

    for index, record in enumerate(records, start=1):
        candidates: Sequence[Candidate] = model.predict(record.spectrum, top_k=top_k)
        if candidates:
            answered += 1
        smiles_list = [c.smiles for c in candidates]

        for candidate in candidates:
            candidate_count += 1
            if is_valid(candidate.smiles):
                valid += 1
                if formula_matches(candidate.smiles, record.molecular_formula):
                    formula_ok += 1
                if integration_consistent(candidate.smiles, record.spectrum.total_h):
                    integration_ok += 1

        rank = None
        for position, smiles in enumerate(smiles_list, start=1):
            if same_molecule(smiles, record.smiles):
                rank = position
                break
        for k in hits:
            if rank is not None and rank <= k:
                hits[k] += 1

        confidences.append(candidates[0].probability if candidates else 0.0)
        correct_top1.append(rank == 1)
        similarities = [
            s for s in (tanimoto(smiles, record.smiles) for smiles in smiles_list)
            if s is not None
        ]
        top1_similarity.append(similarities[0] if similarities else 0.0)
        best_similarity.append(max(similarities) if similarities else 0.0)

        if progress_every and index % progress_every == 0:
            print(f"  {index}/{len(records)} scored", flush=True)

    n = len(records) or 1
    metrics = {
        "n_spectra": len(records),
        "top1": hits[1] / n,
        "top3": hits[3] / n,
        "top5": hits[5] / n,
        "coverage": answered / n,
        "valid_smiles": valid / candidate_count if candidate_count else 0.0,
        "formula_match": formula_ok / candidate_count if candidate_count else 0.0,
        "integration_consistent": (
            integration_ok / candidate_count if candidate_count else 0.0
        ),
        "mean_top1_probability": sum(confidences) / n,
        "mean_top1_tanimoto": sum(top1_similarity) / n,
        "mean_best_of_5_tanimoto": sum(best_similarity) / n,
        "ece": _expected_calibration_error(confidences, correct_top1),
    }

    describe = getattr(model, "describe", None)
    return Report(
        model=describe() if callable(describe) else {"name": str(model)},
        dataset={"name": dataset_name, "n_spectra": len(records)},
        metrics=metrics,
        runtime_seconds=round(time.time() - started, 2),
    )


__all__ = ["Report", "TOP_K", "evaluate"]
