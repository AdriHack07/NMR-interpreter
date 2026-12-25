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

from ..eval.evaluate import SCORER_VERSION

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
    #: The same accuracy figures split by dataset source and heavy-atom count,
    #: as the scorer reports them. One pooled average over spectra from ten to
    #: thirty-plus heavy atoms, half of them without J-values, says too little
    #: to steer the search.
    strata: dict[str, Any] = field(default_factory=dict)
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
        """What the loop optimises. One definition, in `tuning.objective_value`,
        so the inner loop and the leaderboard cannot rank models differently —
        they used to agree only by coincidence."""
        from .tuning import objective_value

        return objective_value(self.test_metrics)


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
        self.explore_every = max(1, explore_every)
        #: Runs already in the notebook, so exploration is counted over the
        #: whole history rather than over one CLI invocation.
        self.runs_recorded = len(entries)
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
        """True when this run must go to an empty or weak niche.

        Counted over every run in the notebook, not over the runs in this
        invocation of the CLI: `--runs 1`, the default, meant `run_index` was
        always 0 and the loop never explored once.
        """
        return (self.runs_recorded + run_index) % self.explore_every == (
            self.explore_every - 1
        )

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
            lines.append(f"  {' x '.join(niche)}: {entry.model_name} "
                         f"{metrics_line(entry)}")
        return "\n".join(lines)


def metrics_line(entry: Entry) -> str:
    """The metrics a reader needs to tell a real result from a bought one.

    top-5 and similarity alone hid everything that exposes a bad model: a
    retriever with no novel candidates at all, a model that bought similarity
    by ignoring the given formula, one that answered 4% of the spectra, and a
    figure from a 200-spectrum sample sitting next to one from all 38,918.
    """
    m = entry.test_metrics
    parts = [
        f"top5_2d={m.get('top5_2d', m.get('top5', 0.0)):.3f}",
        f"top5={m.get('top5', 0.0):.3f}",
        f"tanimoto={m.get('mean_best_of_5_tanimoto', 0.0):.3f}",
        f"formula={m.get('formula_match', 0.0):.2f}",
        # Absent is not 1.00 either: a row scored before the chemistry filter
        # existed was never filtered.
        "sane=" + (f"{m['sane_candidate_rate']:.2f}"
                   if "sane_candidate_rate" in m else "n/a"),
        f"valid={m.get('valid_smiles', 0.0):.2f}",
        # Absent is not zero: a run scored before novelty was measured, or with
        # no training set handed to the scorer, knows nothing about it.
        "novel=" + (f"{m['novel_candidate_rate']:.2f}"
                    if "novel_candidate_rate" in m else "n/a"),
        f"coverage={m.get('coverage', 0.0):.2f}",
        f"n={int(m.get('n_spectra', entry.test_spectra) or 0)}",
    ]
    if not entry.confirmed:
        parts.append("(sample, not confirmed)")
    if m.get("scorer_version", 1) < SCORER_VERSION:
        parts.append(f"(scorer v{int(m.get('scorer_version', 1))}, "
                     "not comparable)")
    return " ".join(parts)


def leaderboard_lines(notebook: Notebook, n: int = 10) -> str:
    """A compact leaderboard, the text the researcher is shown."""
    best = notebook.best(n)
    if not best:
        return "nothing scored yet"
    return "\n".join(
        f"  {entry.model_name} ({'x'.join(entry.niche or ('?', '?', '?'))}): "
        f"{metrics_line(entry)}"
        for entry in best
    )


__all__ = [
    "Entry",
    "NICHE_AXES",
    "NicheGrid",
    "Notebook",
    "SCORER_VERSION",
    "STATUS_BROKEN",
    "STATUS_REJECTED",
    "STATUS_SCORED",
    "STATUS_SKIPPED",
    "leaderboard_lines",
    "metrics_line",
]
