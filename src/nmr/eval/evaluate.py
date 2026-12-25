"""The fixed scorer. Every model is judged by this file and nothing else.

Scorer version 3. Versions 1 and 2 are not comparable with it: v3 passes every
candidate through the hard chemistry filter in `src/nmr/chem/sanity.py` before
anything is ranked, so a candidate that cannot exist is deleted rather than
occupying one of the five places. Models scored under v2 had no such filter;
`scorer_version` in the metrics says which scorer produced a row, and
`--no-sanity-filter` reproduces the v2 behaviour exactly for an A/B.

Version 1's numbers are not comparable with v2's either: it read whatever a
model returned without capping it at `top_k` or clipping its probabilities, so
similarity and calibration could both be bought without answering better.
Every run scored under v1 was 0% top-5, so nothing of value is lost there.

Metrics
  top1, top3, top5          share of spectra whose true molecule is in the
                            first 1 / 3 / 5 candidates, by full InChIKey
                            (stereochemistry included)
  top1_2d, top3_2d, top5_2d the same by 2D connectivity — the first InChIKey
                            block, which is also what the splits are built on.
                            1D 1H NMR in an achiral solvent cannot distinguish
                            enantiomers, so this is the number that measures
                            what the data can actually support; the strict
                            numbers above stay next to it.
  valid_smiles              share of returned candidates RDKit can parse
  formula_match             share of candidates with the given formula
  integration_consistent    share of candidates whose proton count agrees with
                            the reported integration, both ways. Read it
                            against `integration_consistent_ceiling`, the same
                            figure for the test set's own true molecules: on
                            this data that ceiling is 0.61, because NMRShiftDB2
                            reports one line per proton environment rather than
                            per proton. A model at 0.62 is not returning
                            nonsense, it is at the ceiling, which is why this
                            check is measured and not filtered on.
  sane_candidate_rate       share of the candidates a model returned that
                            survive the chemistry filter
  filtered_candidates       how many were deleted, and
  filter_reasons            which rule deleted them, rule name -> count. This
                            is the number that says whether a model leans on
                            structures that cannot exist.
  novel_candidate_rate      share of candidates whose skeleton is not in the
                            training set (0.0 when no training set was given):
                            a retrieval model sits at 0 here, and no model can
                            score above 0% top-5 without leaving it
  ece                       expected calibration error of the top-1
                            probability (10 bins), over answered spectra only
  brier                     mean squared error of the top-1 probability
  mean_top1_probability     average confidence in the first candidate
  mean_top1_tanimoto        how close the first candidate is to the true
                            molecule (ECFP4 Tanimoto), and the same for the
                            best of the five. Averaged over every spectrum, so
                            abstaining costs similarity; `*_answered` is the
                            same average over answered spectra only, which is
                            how a model that answers rarely but well is read.
  coverage                  share of spectra the model answered at all

`Report.strata` carries the same accuracy figures split by dataset source and
by heavy-atom count, because one flat average over 38,918 spectra of wildly
different difficulty says very little.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Iterable, Sequence

from ..chem import sanity
from ..chem.checkers import (
    formula_matches,
    heavy_atom_count,
    integration_consistent,
    is_valid,
    same_molecule,
    same_skeleton,
    skeleton,
    tanimoto,
)
from ..data.schema import Record
from ..models.base import Candidate, normalise

TOP_K = 5

#: Bumped whenever a change to this file makes old numbers incomparable.
SCORER_VERSION = 3

#: How many spectra are handed to `predict_batch` at a time.
BATCH = 256

#: Heavy-atom buckets for the stratified report.
SIZE_BUCKETS = ((0, 10, "<=10"), (11, 15, "11-15"), (16, 20, "16-20"),
                (21, 10_000, ">20"))


@dataclass
class Report:
    model: dict
    dataset: dict
    metrics: dict
    runtime_seconds: float
    strata: dict = field(default_factory=dict)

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
    """Calibration of the top-1 probability, over answered spectra only.

    Probabilities are clamped into [0, 1] by `normalise` before they get here,
    so nothing can fall outside every bin. Spectra the model did not answer
    are left out rather than counted as a confident zero: they are an
    abstention, and `coverage` is where an abstention shows up.
    """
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


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def _bucket(n: int | None) -> str:
    if n is None:
        return "unknown"
    for low, high, label in SIZE_BUCKETS:
        if low <= n <= high:
            return label
    return "unknown"


def _batched_predictions(model, records: Sequence[Record], top_k: int,
                         progress_every: int = 0,
                         sanity_rules: Sequence[sanity.Rule] | None = None,
                         removed: Counter | None = None):
    """Yield `(record, candidates)`, normalised, a batch at a time.

    `predict_batch` is used where a model provides one — the default on
    `BaseModel` loops over `predict`, so a model that cannot batch is
    unaffected, and one that can is no longer scored one spectrum at a time.

    When `sanity_rules` is given, every candidate is passed through the hard
    chemistry filter here, before anything is ranked or counted, and what was
    deleted is tallied into `removed` by rule name. The filter runs after
    `normalise`, so a model cannot buy places back by padding its list.
    """
    done = 0
    for start in range(0, len(records), BATCH):
        chunk = records[start : start + BATCH]
        batch = getattr(model, "predict_batch", None)
        if callable(batch):
            answers = batch([r.spectrum for r in chunk], top_k=top_k)
        else:
            answers = [model.predict(r.spectrum, top_k=top_k) for r in chunk]
        for record, candidates in zip(chunk, answers):
            # The cap and the clipping are the scorer's, not the model's: a
            # model that returns 500 candidates is scored on five.
            kept = normalise(list(candidates or ()), top_k)
            if sanity_rules is not None:
                kept, gone = sanity.filter_candidates(
                    kept, record.spectrum, sanity_rules)
                if removed is not None:
                    removed.update(gone)
                    removed["_returned"] += len(kept) + sum(gone.values())
            elif removed is not None:
                removed["_returned"] += len(kept)
            yield record, kept
            done += 1
            if progress_every and done % progress_every == 0:
                print(f"  {done}/{len(records)} scored", flush=True)


def evaluate(
    model,
    records: Sequence[Record],
    top_k: int = TOP_K,
    dataset_name: str = "unnamed",
    progress_every: int = 0,
    known_skeletons: Iterable[str] | None = None,
    sanity_filter: bool = True,
    sanity_rules: Sequence[str] | None = None,
) -> Report:
    """Score a model on a list of records. The model is never told the answer.

    `known_skeletons` is the set of 2D skeletons the model was trained on; pass
    it to get `novel_candidate_rate`.

    `sanity_filter` is the hard chemistry filter of `nmr.chem.sanity`: every
    candidate that breaks a rule is deleted before anything is ranked. Set it
    to False to score exactly as scorer v2 did, which is how the filter's
    effect on a model is measured; `sanity_rules` names a different rule set
    than the default one.
    """
    started = time.time()
    applied = sanity.rules(sanity_rules) if sanity_filter else None
    removed: Counter = Counter()
    known = set(known_skeletons) if known_skeletons is not None else None

    hits = {1: 0, 3: 0, 5: 0}
    hits_2d = {1: 0, 3: 0, 5: 0}
    answered = 0
    candidate_count = 0
    valid = 0
    formula_ok = 0
    integration_ok = 0
    novel = 0
    confidences: list[float] = []
    correct_top1: list[bool] = []
    top1_similarity: list[float] = []
    best_similarity: list[float] = []
    answered_best: list[float] = []
    # (source, size bucket, exact hit <=5, 2d hit <=5, 2d hit ==1, similarity)
    per_record: list[tuple[str, str, bool, bool, bool, float]] = []

    for record, candidates in _batched_predictions(
        model, records, top_k, progress_every, applied, removed
    ):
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
                if known is not None and skeleton(candidate.smiles) not in known:
                    novel += 1

        rank = rank_2d = None
        for position, smiles in enumerate(smiles_list, start=1):
            if rank is None and same_molecule(smiles, record.smiles):
                rank = position
            if rank_2d is None and same_skeleton(smiles, record.smiles):
                rank_2d = position
            if rank is not None and rank_2d is not None:
                break
        for k in hits:
            if rank is not None and rank <= k:
                hits[k] += 1
            if rank_2d is not None and rank_2d <= k:
                hits_2d[k] += 1

        if candidates:
            confidences.append(candidates[0].probability)
            correct_top1.append(rank == 1)
        similarities = [
            s for s in (tanimoto(smiles, record.smiles) for smiles in smiles_list)
            if s is not None
        ]
        top1_similarity.append(similarities[0] if similarities else 0.0)
        best = max(similarities) if similarities else 0.0
        best_similarity.append(best)
        if candidates:
            answered_best.append(best)
        per_record.append((
            record.source,
            _bucket(heavy_atom_count(record.smiles)),
            rank is not None and rank <= 5,
            rank_2d is not None and rank_2d <= 5,
            rank_2d == 1,
            best,
        ))

    returned = removed.pop("_returned", 0)
    deleted = sum(removed.values())
    n = len(records) or 1
    metrics = {
        "scorer_version": SCORER_VERSION,
        "n_spectra": len(records),
        "top1": hits[1] / n,
        "top3": hits[3] / n,
        "top5": hits[5] / n,
        "top1_2d": hits_2d[1] / n,
        "top3_2d": hits_2d[3] / n,
        "top5_2d": hits_2d[5] / n,
        "coverage": answered / n,
        "valid_smiles": _share(valid, candidate_count),
        "formula_match": _share(formula_ok, candidate_count),
        "integration_consistent": _share(integration_ok, candidate_count),
        "novel_candidate_rate": (
            _share(novel, candidate_count) if known is not None else 0.0
        ),
        "mean_top1_probability": sum(confidences) / n,
        "mean_top1_tanimoto": sum(top1_similarity) / n,
        "mean_best_of_5_tanimoto": sum(best_similarity) / n,
        "mean_best_of_5_tanimoto_answered": _mean(answered_best),
        "sanity_filter": bool(sanity_filter),
        "sanity_rules": [rule.name for rule in (applied or ())],
        "sane_candidate_rate": _share(returned - deleted, returned),
        "filtered_candidates": deleted,
        "filter_reasons": dict(sorted(removed.items())),
        "integration_consistent_ceiling": _integration_ceiling(records),
        "ece": _expected_calibration_error(confidences, correct_top1),
        "brier": _mean([(c - (1.0 if k else 0.0)) ** 2
                        for c, k in zip(confidences, correct_top1)]),
    }

    describe = getattr(model, "describe", None)
    return Report(
        model=describe() if callable(describe) else {"name": str(model)},
        dataset={"name": dataset_name, "n_spectra": len(records)},
        metrics=metrics,
        runtime_seconds=round(time.time() - started, 2),
        strata=_strata(per_record),
    )


def _integration_ceiling(records: Sequence[Record]) -> float:
    """`integration_consistent` for the true molecules of these spectra.

    The highest score any correct model could get. On the frozen test set it is
    0.61, not 1.0, so the raw figure on its own says nothing about a model.
    """
    if not records:
        return 0.0
    passing = sum(
        1 for r in records
        if integration_consistent(r.smiles, r.spectrum.total_h)
    )
    return passing / len(records)


def _strata(rows: Sequence[tuple[str, str, bool, bool, bool, float]]) -> dict:
    """The same accuracy figures by dataset source and by molecule size.

    Half the frozen test set comes from NMRShiftDB2, which has no J-values and
    no multiplicities, and the spectra run from ten heavy atoms to over thirty.
    A model can be good at one slice and hopeless at another, and one pooled
    average hides which.
    """
    out: dict[str, dict[str, dict[str, float]]] = {"source": {}, "heavy_atoms": {}}
    groups: dict[tuple[str, str], list] = {}
    for source, bucket, hit, hit_2d, hit1_2d, similarity in rows:
        groups.setdefault(("source", source), []).append(
            (hit, hit_2d, hit1_2d, similarity))
        groups.setdefault(("heavy_atoms", bucket), []).append(
            (hit, hit_2d, hit1_2d, similarity))
    for (axis, key), values in groups.items():
        total = len(values)
        out[axis][key] = {
            "n_spectra": total,
            "top5": _share(sum(1 for v in values if v[0]), total),
            "top5_2d": _share(sum(1 for v in values if v[1]), total),
            "top1_2d": _share(sum(1 for v in values if v[2]), total),
            "mean_best_of_5_tanimoto": _mean([v[3] for v in values]),
        }
    for axis in out:
        out[axis] = dict(sorted(out[axis].items()))
    return out


def training_skeletons(records: Iterable[Record]) -> set[str]:
    """Every 2D skeleton in a training set, for `novel_candidate_rate`.

    Uses the record's stored InChIKey where there is one, so it costs nothing
    on a set that `build_datasets.py` has already keyed.
    """
    out: set[str] = set()
    for record in records:
        key = record.inchikey or skeleton(record.smiles)
        if key:
            out.add(key.split("-")[0])
    return out


__all__ = ["Report", "SCORER_VERSION", "TOP_K", "evaluate", "training_skeletons"]
