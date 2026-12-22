"""The lab notebook, the leaderboard and the niche grid.

Everything the outer loop remembers lives in two files:

    results/notebook.jsonl     one line per experiment, successes and failures
    results/leaderboard.jsonl  one line per scored run

The niche grid is derived from the notebook, never stored separately, so it
cannot drift out of step with what actually happened.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# The axis a model is placed on. A niche is one cell of the grid.
NICHE_AXES = ("input_representation", "output_representation", "family")

# How a run ended.
STATUS_SCORED = "scored"
STATUS_REJECTED = "rejected"  # the generated code failed a guardrail
STATUS_BROKEN = "broken"  # it ran but crashed or failed the contract
STATUS_SKIPPED = "skipped"


@dataclass
class Entry:
    """One experiment, written whatever the outcome."""

    run_id: str
    hypothesis: str
    model_name: str
    status: str
    idea_source: str = "agent"  # "user", "agent" or "seed"
    idea_id: str | None = None
    niche: tuple[str, str, str] | None = None
    code_path: str | None = None
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    val_metrics: dict[str, float] = field(default_factory=dict)
    test_metrics: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    #: How many spectra the test metrics are from, and whether that was the
    #: whole frozen test set. A run scored on a search sample is a signal, not
    #: a result: it has to be confirmed on the full set before it counts.
    test_spectra: int = 0
    confirmed: bool = True
    #: Wall-clock seconds for the whole run, writing the model included. The
    #: harness runs are judged partly on this: a loop that takes an hour a run
    #: spends a five-hour quota window on five experiments.
    duration_s: float = 0.0
    researcher: str = "scripted"
    notes: str = ""
    timestamp: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S"))

    def as_json(self) -> str:
        data = asdict(self)
        if self.niche is not None:
            data["niche"] = list(self.niche)
        return json.dumps(data, sort_keys=True)

    @property
    def score(self) -> float:
        """What the loop optimises: top-5 on the frozen test set, with
        best-of-5 similarity as the tie-break while every model scores zero."""
        top5 = float(self.test_metrics.get("top5", 0.0))
        tanimoto = float(self.test_metrics.get("mean_best_of_5_tanimoto", 0.0))
        return top5 + 0.001 * tanimoto


class Notebook:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, entry: Entry) -> Entry:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            handle.write(entry.as_json() + "\n")
        return entry

    def entries(self) -> list[Entry]:
        if not self.path.exists():
            return []
        out: list[Entry] = []
        for line in self.path.read_text().splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            if isinstance(data.get("niche"), list):
                data["niche"] = tuple(data["niche"])
            known = {f for f in Entry.__dataclass_fields__}
            out.append(Entry(**{k: v for k, v in data.items() if k in known}))
        return out

    def scored(self) -> list[Entry]:
        return [e for e in self.entries() if e.status == STATUS_SCORED]

    def unconfirmed(self) -> list[Entry]:
        """Scored on a search sample and never re-scored on the whole set."""
        confirmed = {e.model_name for e in self.scored() if e.confirmed}
        return [e for e in self.scored()
                if not e.confirmed and e.model_name not in confirmed]

    def best(self, n: int = 10) -> list[Entry]:
        return sorted(self.scored(), key=lambda e: -e.score)[:n]

    def tried_model_names(self) -> set[str]:
        return {e.model_name for e in self.entries()}


class NicheGrid:
    """Keeps the best model per niche, not only the best overall.

    A niche is (input representation, output representation, model family).
    The loop is told to aim at an empty or weak niche every `explore_every`
    runs, so the search does not collapse onto one idea.
    """

    def __init__(self, entries: Sequence[Entry], explore_every: int = 5) -> None:
        self.explore_every = explore_every
        self.best_by_niche: dict[tuple[str, str, str], Entry] = {}
        self.attempts: dict[tuple[str, str, str], int] = {}
        for entry in entries:
            niche = entry.niche
            if niche is None:
                continue
            niche = tuple(niche)
            self.attempts[niche] = self.attempts.get(niche, 0) + 1
            if entry.status != STATUS_SCORED:
                continue
            current = self.best_by_niche.get(niche)
            if current is None or entry.score > current.score:
                self.best_by_niche[niche] = entry

    @property
    def filled(self) -> int:
        return len(self.best_by_niche)

    def should_explore(self, run_index: int) -> bool:
        """True when this run must go to an empty or weak niche."""
        return run_index > 0 and run_index % self.explore_every == 0

    def weakest(self, n: int = 5) -> list[tuple[tuple[str, str, str], float]]:
        return sorted(
            ((niche, entry.score) for niche, entry in self.best_by_niche.items()),
            key=lambda item: item[1],
        )[:n]

    def untried_combinations(
        self, inputs: Iterable[str], outputs: Iterable[str], families: Iterable[str]
    ) -> list[tuple[str, str, str]]:
        return [
            (i, o, f)
            for i in inputs
            for o in outputs
            for f in families
            if (i, o, f) not in self.attempts
        ]

    def summary(self) -> str:
        if not self.best_by_niche:
            return "no niche has a scored model yet"
        lines = []
        for niche, entry in sorted(self.best_by_niche.items(), key=lambda i: -i[1].score):
            lines.append(
                f"  {' x '.join(niche)}: {entry.model_name} "
                f"top5={entry.test_metrics.get('top5', 0.0):.3f} "
                f"tanimoto={entry.test_metrics.get('mean_best_of_5_tanimoto', 0.0):.3f}"
            )
        return "\n".join(lines)


def leaderboard_lines(notebook: Notebook, n: int = 10) -> str:
    """A compact leaderboard, the text the researcher is shown."""
    best = notebook.best(n)
    if not best:
        return "nothing scored yet"
    rows = []
    for entry in best:
        rows.append(
            f"  {entry.model_name} ({'x'.join(entry.niche or ('?', '?', '?'))}): "
            f"top1={entry.test_metrics.get('top1', 0.0):.3f} "
            f"top5={entry.test_metrics.get('top5', 0.0):.3f} "
            f"tanimoto={entry.test_metrics.get('mean_best_of_5_tanimoto', 0.0):.3f}"
            + ("" if entry.confirmed
               else f" (sample of {entry.test_spectra}, not confirmed)")
        )
    return "\n".join(rows)


__all__ = [
    "Entry",
    "NICHE_AXES",
    "NicheGrid",
    "Notebook",
    "STATUS_BROKEN",
    "STATUS_REJECTED",
    "STATUS_SCORED",
    "STATUS_SKIPPED",
    "leaderboard_lines",
]
