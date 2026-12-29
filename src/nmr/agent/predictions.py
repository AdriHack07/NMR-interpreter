"""Per-spectrum model predictions saved beside each scored run.

A scored run's aggregate metrics say how often the model was right, but not
*which* five molecules it guessed for each spectrum. Saving one JSON line per
spectrum lets two models be compared answer by answer and lets later ensembling
pool their guesses without re-training or touching the fixed scorer.

Format (one JSON object per line, in the order scored):

    {"record_id": "...", "candidates": [{"smiles": "...", "probability": 0.4}, ...]}

Ground-truth answers are never written to this file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator, Sequence

from ..chem import sanity
from ..data.schema import Record
from ..eval.evaluate import BATCH, TOP_K
from ..models.base import Candidate, normalise


class RecordingModel:
    """Transparent proxy that records normalised top-k guesses during `evaluate()`.

    `src/nmr/eval/evaluate.py` is protected and returns only aggregate totals.
    Wrapping the fitted model here lets the loop capture the exact predictions
    produced during scoring without modifying the scorer, without altering any
    metric, and without running a slow model over the spectra a second time.
    """

    def __init__(self, model) -> None:
        self._model = model
        self.recorded: list[list[Candidate]] = []
        self._has_batch = callable(getattr(model, "predict_batch", None))

    def predict(self, spectrum, top_k: int = TOP_K):
        raw = list(self._model.predict(spectrum, top_k=top_k) or ())
        self.recorded.append(normalise(raw, top_k))
        return raw

    def describe(self) -> dict:
        fn = getattr(self._model, "describe", None)
        return fn() if callable(fn) else {"name": str(self._model)}

    def __str__(self) -> str:
        return str(self._model)

    def __getattr__(self, name: str):
        if name == "predict_batch":
            if self._has_batch:
                return self._predict_batch
            raise AttributeError(name)
        return getattr(self._model, name)

    def _predict_batch(self, spectra, top_k: int = TOP_K):
        raw_batch = self._model.predict_batch(spectra, top_k=top_k)
        materialised = [list(candidates or ()) for candidates in raw_batch]
        for candidates in materialised:
            self.recorded.append(normalise(candidates, top_k))
        return materialised


def prediction_path(
    directory: str | Path, run_id: str, model_name: str
) -> Path:
    """Deterministic file path for one scored run's per-spectrum guesses."""
    safe_run = re.sub(r"[^A-Za-z0-9._-]+", "_", str(run_id)).strip("_") or "run"
    safe_model = (
        re.sub(r"[^A-Za-z0-9._-]+", "_", str(model_name)).strip("_") or "model"
    )
    return Path(directory) / f"{safe_run}-{safe_model}.jsonl"


def predict_records(
    model,
    records: Sequence[Record],
    top_k: int = TOP_K,
) -> list[list[Candidate]]:
    """Run `model` over `records` in batches, returning normalised top-k lists."""
    out: list[list[Candidate]] = []
    batch_fn = getattr(model, "predict_batch", None)
    for start in range(0, len(records), BATCH):
        chunk = records[start : start + BATCH]
        if callable(batch_fn):
            answers = batch_fn([r.spectrum for r in chunk], top_k=top_k)
        else:
            answers = [model.predict(r.spectrum, top_k=top_k) for r in chunk]
        for candidates in answers:
            out.append(normalise(list(candidates or ()), top_k))
    return out


def save_predictions(
    path: str | Path,
    records: Sequence[Record],
    candidates_per_record: Sequence[Sequence[Candidate]] | None = None,
    *,
    model=None,
    top_k: int = TOP_K,
    sanity_filter: bool = True,
    already_normalised: bool = False,
) -> Path:
    """Write each spectrum's guesses to `path`, one JSON line per spectrum.

    Applies the same `normalise` and (when `sanity_filter` is on) hard
    chemistry filter as `evaluate()`, so the saved guesses match what was
    ranked. If `candidates_per_record` is absent or does not match `records`,
    runs `model` over `records` directly.
    """
    if candidates_per_record is None or len(candidates_per_record) != len(records):
        if model is None:
            raise ValueError(
                "need either candidates matching records or a model to predict"
            )
        candidates_per_record = predict_records(model, records, top_k=top_k)
        already_normalised = True

    applied = sanity.rules() if sanity_filter else None
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for record, candidates in zip(records, candidates_per_record):
                kept = (
                    list(candidates)
                    if already_normalised
                    else normalise(list(candidates or ()), top_k)
                )
                if applied is not None:
                    kept, _gone = sanity.filter_candidates(
                        kept, record.spectrum, applied
                    )
                row = {
                    "record_id": record.record_id,
                    "candidates": [
                        {
                            "smiles": c.smiles,
                            "probability": float(c.probability),
                        }
                        for c in kept
                    ],
                }
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def iter_predictions(path: str | Path) -> Iterator[tuple[str, list[Candidate]]]:
    """Stream `(record_id, candidates)` pairs from a saved predictions file."""
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            data = json.loads(line)
            yield (
                str(data["record_id"]),
                [
                    Candidate(
                        smiles=str(c["smiles"]),
                        probability=float(c["probability"]),
                    )
                    for c in (data.get("candidates") or ())
                ],
            )


def load_predictions(path: str | Path) -> dict[str, list[Candidate]]:
    """Read a saved predictions JSONL file into `{record_id: [Candidate, ...]}`."""
    return dict(iter_predictions(path))


__all__ = [
    "RecordingModel",
    "iter_predictions",
    "load_predictions",
    "predict_records",
    "prediction_path",
    "save_predictions",
]
