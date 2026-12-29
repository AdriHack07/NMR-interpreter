"""Pool the saved per-spectrum guesses of several models into one consensus list.

Each scored run writes its five guesses per spectrum to a JSONL file beside
the notebook (`src/nmr/agent/predictions.py`). Pooling reads those files back
and scores every proposed molecule by:

  1. how many distinct models independently proposed it (agreement boost),
  2. how highly each model ranked it (reciprocal rank), and
  3. the probability each model placed on it (kept secondary so one
     uncalibrated model cannot drown out multi-model agreement).

With the default weights (`vote_weight=1.0`, `rank_weight=1.0`, `rrf_k=1.0`,
`prob_weight=0.15`), a single model contributes at most 1.65 (rank 1, p=1.0),
two agreeing models contribute at least 2.33, and three agreeing models
contribute at least 3.50. Molecules are grouped by 2D skeleton by default so
two models proposing enantiomers of the same connectivity still count as
agreement, matching `top5_2d`, while one model emitting two stereoisomers of
the same skeleton only gets one vote.

No training, no GPU, and no changes to the fixed scorer are required.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from ..chem.checkers import canonical_smiles, skeleton
from ..data.schema import Record
from ..eval.evaluate import TOP_K
from ..models.base import BaseModel, Candidate, normalise
from .notebook import Entry, IncomparableScorerError, Notebook, scorer_version_of
from .predictions import load_predictions


@dataclass(frozen=True)
class PoolConfig:
    """Weights controlling how per-model guesses are combined."""

    top_k: int = TOP_K
    vote_weight: float = 1.0
    rank_weight: float = 1.0
    rrf_k: float = 1.0
    prob_weight: float = 0.15
    by_skeleton: bool = True

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.vote_weight < 0 or self.rank_weight < 0 or self.prob_weight < 0:
            raise ValueError("pooling weights must be non-negative")
        if self.rrf_k < 0:
            raise ValueError("rrf_k must be non-negative")
        if self.vote_weight == 0 and self.rank_weight == 0 and self.prob_weight == 0:
            raise ValueError("at least one pooling weight must be positive")


@dataclass(frozen=True)
class PoolStats:
    """Summary of one pooling pass."""

    n_models: int
    n_spectra: int
    answered: int
    agreed_top1: int
    agreed_any: int
    source_paths: tuple[str, ...] = ()
    source_models: tuple[str, ...] = ()

    @property
    def top1_agreement_rate(self) -> float:
        return self.agreed_top1 / self.answered if self.answered else 0.0

    @property
    def any_agreement_rate(self) -> float:
        return self.agreed_any / self.answered if self.answered else 0.0


def _clean_prob(value: float) -> float:
    prob = float(value)
    if prob != prob:  # NaN
        return 0.0
    return min(1.0, max(0.0, prob))


def _molecule_key(smiles: str, by_skeleton: bool = True) -> str:
    if by_skeleton:
        key = skeleton(smiles)
        if key:
            return key
    return canonical_smiles(smiles) or smiles


def _validate_weights(
    n_models: int, weights: Sequence[float] | None
) -> list[float]:
    if weights is None:
        return [1.0] * n_models
    resolved = [float(w) for w in weights]
    if len(resolved) != n_models:
        raise ValueError(
            f"expected {n_models} model weights, got {len(resolved)}"
        )
    if any(w < 0 or w != w for w in resolved):
        raise ValueError("model weights must be finite and non-negative")
    if sum(resolved) <= 0:
        raise ValueError("at least one model weight must be positive")
    return resolved


def _pool_one_spectrum(
    lists_per_model: Sequence[Sequence[Candidate]],
    weights: Sequence[float],
    config: PoolConfig,
) -> tuple[list[Candidate], bool, bool]:
    scores: dict[str, float] = defaultdict(float)
    votes: dict[str, int] = defaultdict(int)
    best_rank: dict[str, int] = {}
    rep_scores: dict[str, dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )

    for candidates, weight in zip(lists_per_model, weights):
        if weight <= 0:
            continue
        # Each model votes at most once per molecule/skeleton so emitting
        # multiple stereoisomers of one molecule cannot mimic consensus.
        per_model: dict[str, tuple[int, float, str]] = {}
        for rank, candidate in enumerate(candidates or (), start=1):
            smiles = str(candidate.smiles)
            if not smiles:
                continue
            prob = _clean_prob(candidate.probability)
            key = _molecule_key(smiles, config.by_skeleton)
            existing = per_model.get(key)
            if existing is None:
                per_model[key] = (rank, prob, smiles)
            elif prob > existing[1]:
                per_model[key] = (existing[0], prob, existing[2])

        for key, (rank, prob, smiles) in per_model.items():
            contrib = weight * (
                config.vote_weight
                + config.rank_weight / (rank + config.rrf_k)
                + config.prob_weight * prob
            )
            scores[key] += contrib
            votes[key] += 1
            prev_rank = best_rank.get(key)
            if prev_rank is None or rank < prev_rank:
                best_rank[key] = rank
            canon = canonical_smiles(smiles) or smiles
            rep_scores[key][canon] += contrib

    if not scores:
        return [], False, False

    def representative(key: str) -> str:
        options = rep_scores[key]
        return sorted(options.items(), key=lambda item: (-item[1], item[0]))[0][0]

    reps = {key: representative(key) for key in scores}
    ranked_keys = sorted(
        scores.keys(),
        key=lambda key: (-scores[key], -votes[key], best_rank[key], reps[key]),
    )
    top_keys = ranked_keys[: config.top_k]
    total_score = sum(scores.values())
    if total_score > 0.0:
        raw_candidates = [
            Candidate(smiles=reps[key], probability=scores[key] / total_score)
            for key in top_keys
        ]
    else:
        uniform = 1.0 / len(top_keys)
        raw_candidates = [
            Candidate(smiles=reps[key], probability=uniform)
            for key in top_keys
        ]
    pooled = normalise(raw_candidates, config.top_k)
    agreed_top1 = votes[top_keys[0]] >= 2
    agreed_any = any(votes[key] >= 2 for key in top_keys)
    return pooled, agreed_top1, agreed_any


def pool_spectrum(
    lists_per_model: Sequence[Sequence[Candidate]],
    *,
    weights: Sequence[float] | None = None,
    config: PoolConfig | None = None,
) -> list[Candidate]:
    """Pool one spectrum's candidate lists from several models into top-k."""
    if not lists_per_model:
        return []
    cfg = config or PoolConfig()
    resolved_weights = _validate_weights(len(lists_per_model), weights)
    pooled, _agreed_top1, _agreed_any = _pool_one_spectrum(
        lists_per_model, resolved_weights, cfg
    )
    return pooled


def pool_prediction_maps(
    maps: Sequence[Mapping[str, Sequence[Candidate]]],
    *,
    weights: Sequence[float] | None = None,
    config: PoolConfig | None = None,
    align: str = "intersection",
    spectrum_ids: Sequence[str] | None = None,
    source_paths: Sequence[str] = (),
    source_models: Sequence[str] = (),
) -> tuple[dict[str, list[Candidate]], PoolStats]:
    """Pool `{record_id: candidates}` maps from multiple models."""
    if not maps:
        raise ValueError("need at least one model's predictions to pool")
    cfg = config or PoolConfig()
    resolved_weights = _validate_weights(len(maps), weights)

    if spectrum_ids is not None:
        ids = list(spectrum_ids)
    elif align == "intersection":
        other_sets = [set(m.keys()) for m in maps[1:]]
        ids = [
            rid for rid in maps[0].keys()
            if all(rid in other for other in other_sets)
        ]
        if not ids and any(maps):
            raise ValueError(
                "the selected prediction files have no spectra in common"
            )
    elif align == "union":
        seen: set[str] = set()
        ids = []
        for mapping in maps:
            for rid in mapping.keys():
                if rid not in seen:
                    seen.add(rid)
                    ids.append(rid)
    else:
        raise ValueError(f"unknown align mode {align!r}")

    pooled: dict[str, list[Candidate]] = {}
    answered = 0
    agreed_top1 = 0
    agreed_any = 0
    for rid in ids:
        per_model = [mapping.get(rid, ()) for mapping in maps]
        candidates, hit_top1, hit_any = _pool_one_spectrum(
            per_model, resolved_weights, cfg
        )
        pooled[rid] = candidates
        if candidates:
            answered += 1
        if hit_top1:
            agreed_top1 += 1
        if hit_any:
            agreed_any += 1

    stats = PoolStats(
        n_models=len(maps),
        n_spectra=len(ids),
        answered=answered,
        agreed_top1=agreed_top1,
        agreed_any=agreed_any,
        source_paths=tuple(str(p) for p in source_paths),
        source_models=tuple(str(m) for m in source_models),
    )
    return pooled, stats


def write_pooled_predictions(
    path: str | Path,
    pooled: Mapping[str, Sequence[Candidate]],
) -> Path:
    """Write pooled guesses in the same JSONL format as `predictions.py`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for record_id, candidates in pooled.items():
                row = {
                    "record_id": str(record_id),
                    "candidates": [
                        {
                            "smiles": c.smiles,
                            "probability": float(c.probability),
                        }
                        for c in candidates
                    ],
                }
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def pool_prediction_files(
    paths: Sequence[str | Path],
    output_path: str | Path | None = None,
    *,
    weights: Sequence[float] | None = None,
    config: PoolConfig | None = None,
    align: str = "intersection",
    model_names: Sequence[str] | None = None,
) -> tuple[dict[str, list[Candidate]], PoolStats, Path | None]:
    """Read two or more saved prediction files and pool their guesses."""
    resolved_paths = [Path(p) for p in paths]
    if len(resolved_paths) < 2:
        raise ValueError("need at least two prediction files to pool")
    for path in resolved_paths:
        if not path.is_file():
            raise FileNotFoundError(f"predictions file not found: {path}")

    maps = [load_predictions(path) for path in resolved_paths]
    names = (
        tuple(model_names)
        if model_names is not None
        else tuple(path.stem for path in resolved_paths)
    )
    pooled, stats = pool_prediction_maps(
        maps,
        weights=weights,
        config=config,
        align=align,
        source_paths=[str(p) for p in resolved_paths],
        source_models=names,
    )
    written = (
        write_pooled_predictions(output_path, pooled)
        if output_path is not None
        else None
    )
    return pooled, stats, written


def resolve_prediction_path(
    raw_path: str | Path, root: Path | None = None
) -> Path:
    """Resolve a stored predictions path against cwd or repository root."""
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    if root is not None:
        anchored = Path(root) / candidate
        if anchored.is_file():
            return anchored
    return candidate


def _is_ensemble_entry(entry: Entry) -> bool:
    return bool(
        entry.niche and len(entry.niche) >= 3 and entry.niche[2] == "ensemble"
    )


def select_notebook_entries(
    notebook: Notebook,
    *,
    model_names: Sequence[str] | None = None,
    top_n: int = 0,
    confirmed_only: bool = False,
    root: Path | None = None,
) -> list[Entry]:
    """Pick scored notebook entries whose saved predictions exist on disk."""
    with_files: list[tuple[int, Entry]] = []
    for index, entry in enumerate(notebook.scored()):
        if not entry.predictions_path:
            continue
        if not resolve_prediction_path(entry.predictions_path, root).is_file():
            continue
        if confirmed_only and not entry.confirmed:
            continue
        with_files.append((index, entry))

    if model_names:
        selected: list[Entry] = []
        for name in model_names:
            matches = [
                (idx, e) for idx, e in with_files if e.model_name == name
            ]
            if not matches:
                raise ValueError(
                    f"no scored run with saved guesses found for {name!r}"
                )
            best_entry = max(
                matches,
                key=lambda item: (
                    scorer_version_of(item[1]),
                    1 if item[1].confirmed else 0,
                    item[1].score,
                    item[0],
                ),
            )[1]
            selected.append(best_entry)
        versions = sorted({scorer_version_of(e) for e in selected})
        if len(versions) > 1:
            listed = ", ".join(f"v{v}" for v in versions)
            raise IncomparableScorerError(
                f"cannot pool runs scored by different scorer versions ({listed})"
            )
        return selected

    if top_n <= 0:
        raise ValueError("specify model names or top_n >= 2 to select runs")

    base_entries = [
        (idx, e) for idx, e in with_files if not _is_ensemble_entry(e)
    ]
    if not base_entries:
        raise ValueError(
            "need at least 2 scored models with saved guesses to pool"
        )
    latest_version = max(scorer_version_of(e) for _idx, e in base_entries)
    by_model: dict[str, tuple[int, Entry]] = {}
    for idx, entry in base_entries:
        if scorer_version_of(entry) != latest_version:
            continue
        current = by_model.get(entry.model_name)
        key = (1 if entry.confirmed else 0, entry.score, idx)
        if current is None or key > (
            1 if current[1].confirmed else 0,
            current[1].score,
            current[0],
        ):
            by_model[entry.model_name] = (idx, entry)

    ranked = sorted(
        (item[1] for item in by_model.values()),
        key=lambda e: (-e.score, e.model_name),
    )
    chosen = ranked[:top_n]
    if len(chosen) < 2:
        raise ValueError(
            f"need at least 2 scored models with saved guesses to pool "
            f"(found {len(chosen)})"
        )
    return chosen


def default_pool_name(source_models: Sequence[str]) -> str:
    """Short filesystem-safe name for a pooled ensemble run."""
    if len(source_models) == 2:
        parts = [
            re.sub(r"[^a-z0-9]+", "_", m.lower()).strip("_")[:20] or "model"
            for m in source_models
        ]
        return f"pool_{parts[0]}_{parts[1]}"
    return f"pool_{len(source_models)}models"


class PooledPredictionsModel(BaseModel):
    """Read-only model adapter that serves pre-pooled guesses to `evaluate()`.

    Maps each `Spectrum` object in `records` to its `record_id` by object
    identity, never reading `record.smiles`. That lets the fixed scorer
    evaluate pooled guesses with zero changes to `src/nmr/eval/evaluate.py`.
    """

    input_representation = "pooled_predictions"
    output_representation = "smiles"
    family = "ensemble"

    def __init__(
        self,
        predictions: Mapping[str, Sequence[Candidate]],
        records: Sequence[Record],
        *,
        name: str = "pooled_ensemble",
        source_models: Sequence[str] = (),
        weights: Sequence[float] | None = None,
        config: PoolConfig | None = None,
    ) -> None:
        self.name = name
        self._predictions = {
            str(rid): list(candidates)
            for rid, candidates in predictions.items()
        }
        self._id_by_spectrum = {
            id(record.spectrum): record.record_id for record in records
        }
        self.source_models = tuple(source_models)
        self.weights = tuple(float(w) for w in weights) if weights is not None else None
        self.config = config or PoolConfig()

    def predict(self, spectrum, top_k: int = TOP_K) -> list[Candidate]:
        rid = self._id_by_spectrum.get(id(spectrum))
        if rid is None:
            return []
        return list(self._predictions.get(rid, ()))[:top_k]

    def predict_batch(
        self, spectra, top_k: int = TOP_K
    ) -> list[list[Candidate]]:
        return [self.predict(spectrum, top_k=top_k) for spectrum in spectra]

    def describe(self) -> dict:
        return {
            "name": self.name,
            "input_representation": self.input_representation,
            "output_representation": self.output_representation,
            "family": self.family,
            "class": type(self).__name__,
            "source_models": list(self.source_models),
            "n_models": len(self.source_models),
            "pool_config": asdict(self.config),
        }


__all__ = [
    "PoolConfig",
    "PoolStats",
    "PooledPredictionsModel",
    "default_pool_name",
    "pool_prediction_files",
    "pool_prediction_maps",
    "pool_spectrum",
    "resolve_prediction_path",
    "select_notebook_entries",
    "write_pooled_predictions",
]
