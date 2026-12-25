"""What the notebook says went wrong.

Every fault the first real session hit — a guardrail that banned `model.eval()`,
a 600 s timeout, a prompt that grew with each failure, an idea ticked off by a
run that never scored — was visible in `results/notebook.jsonl` before anyone
read it. This module turns that file into a short list of faults, each with the
run ids that show it, so a researcher can be asked to fix the machinery instead
of being asked for another model.

A fault gets an id (F1, F2, ...). A proposed harness change has to cite one:
"the rejections in F2" is a reason, "prompts could be clearer" is not.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Sequence

from .notebook import (
    Entry,
    NicheGrid,
    STATUS_BROKEN,
    STATUS_REJECTED,
    STATUS_SCORED,
    STATUS_SKIPPED,
)

#: How many runs back a digest looks by default.
DEFAULT_WINDOW = 30


@dataclass
class Fault:
    """One recurring problem, with the runs that show it."""

    kind: str
    detail: str
    runs: list[str] = field(default_factory=list)
    fault_id: str = ""
    #: Set when the count is not "how many runs": waiting ideas, for instance.
    weight: int = 0

    @property
    def count(self) -> int:
        return self.weight or len(self.runs) or 1

    def line(self) -> str:
        where = ", ".join(self.runs[:6])
        if len(self.runs) > 6:
            where += f", and {len(self.runs) - 6} more"
        tail = f" (runs: {where})" if self.runs else ""
        return f"[{self.fault_id}] {self.count}x {self.kind}: {self.detail}{tail}"


def _short(text: str | None, limit: int = 140) -> str:
    """One line. Tracebacks keep their last line, which is the actual error."""
    if not text:
        return "(no reason recorded)"
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    chosen = lines[-1] if lines else ""
    return " ".join(chosen.split())[:limit]


def _family(detail: str) -> str:
    """Group errors that differ only in a name or a number."""
    collapsed = re.sub(r"\b\d+\b", "N", detail)
    collapsed = re.sub(r"'[^']*'", "'X'", collapsed)
    return collapsed


def faults(
    entries: Sequence[Entry],
    pending_ideas: Sequence[str] = (),
    window: int = DEFAULT_WINDOW,
    harness_asks: Sequence[tuple[str, str]] = (),
) -> list[Fault]:
    """The faults visible in the last `window` runs, most frequent first.

    `harness_asks` are changes to the machinery that Adrien has asked for and
    nobody has built yet, as (title, body) pairs from `ideas/harness-inbox.md`.
    They come out first, ahead of anything the notebook shows, because a
    proposal has to cite a fault by id and an ask he wrote is the one reason
    that does not have to be argued from the runs.
    """
    recent = list(entries)[-window:]
    found: list[Fault] = []

    def group(status: str, kind: str) -> None:
        buckets: dict[str, list[str]] = defaultdict(list)
        detail_of: dict[str, str] = {}
        for entry in recent:
            if entry.status != status:
                continue
            detail = _short(entry.error)
            key = _family(detail)
            buckets[key].append(entry.run_id)
            detail_of.setdefault(key, detail)
        for key, runs in buckets.items():
            found.append(Fault(kind=kind, detail=detail_of[key], runs=runs))

    group(STATUS_REJECTED, "proposals rejected before import")
    group(STATUS_BROKEN, "models that crashed or never imported")
    group(STATUS_SKIPPED, "runs that produced no proposal")

    # Niches attempted and never scored: the search is spending runs there for
    # nothing, which is either a hard niche or a harness fault.
    grid = NicheGrid(recent)
    barren = [
        (niche, attempts)
        for niche, attempts in grid.attempts.items()
        if niche not in grid.best_by_niche
    ]
    for niche, attempts in sorted(barren, key=lambda item: -item[1]):
        found.append(
            Fault(
                kind="a niche attempted and never scored",
                detail=f"{' x '.join(niche)} ({attempts} attempts)",
                runs=[e.run_id for e in recent if tuple(e.niche or ()) == niche],
            )
        )

    # Ideas that have waited through several runs.
    if pending_ideas and recent:
        found.append(
            Fault(
                kind="of your ideas still waiting",
                detail="; ".join(list(pending_ideas)[:5])
                + f" — {len(recent)} runs have gone past them",
                runs=[],
                weight=len(pending_ideas),
            )
        )

    # Scored on a sample and never confirmed on the whole frozen set.
    unconfirmed = [e for e in recent if e.status == STATUS_SCORED and not e.confirmed]
    if unconfirmed:
        found.append(
            Fault(
                kind="models scored on a sample and never confirmed",
                detail=", ".join(
                    f"{e.model_name} (sample of {e.test_spectra})" for e in unconfirmed[:5]
                ),
                runs=[e.run_id for e in unconfirmed],
            )
        )

    # Time. A run nobody is watching still costs a five-hour quota window.
    durations = [e.duration_s for e in recent if e.duration_s]
    if durations and statistics.median(durations) > 1800:
        found.append(
            Fault(
                kind="runs slower than half an hour",
                detail=f"median run {statistics.median(durations):.0f}s over "
                       f"{len(durations)} timed runs",
                runs=[e.run_id for e in recent if e.duration_s
                      and e.duration_s > statistics.median(durations)],
            )
        )

    found.sort(key=lambda fault: -fault.count)
    asked = [
        Fault(kind="asked for and not built yet", detail=f"{title} — {body}"[:600])
        for title, body in harness_asks
    ]
    found = asked + found
    for index, fault in enumerate(found, start=1):
        fault.fault_id = f"F{index}"
    return found


def counts(entries: Sequence[Entry]) -> Counter:
    return Counter(entry.status for entry in entries)


def digest(
    entries: Sequence[Entry],
    pending_ideas: Sequence[str] = (),
    window: int = DEFAULT_WINDOW,
    harness_asks: Sequence[tuple[str, str]] = (),
) -> tuple[str, list[Fault]]:
    """The text a researcher is shown about the harness, and the faults in it."""
    recent = list(entries)[-window:]
    if not recent:
        asked = faults([], window=window, harness_asks=harness_asks)
        if not asked:
            return (
                "The notebook is empty: no run has been recorded yet, so there "
                "is no evidence to work from.",
                [],
            )
        return (
            "The notebook is empty, but there are changes asked for:\n"
            + "\n".join(f"  {fault.line()}" for fault in asked),
            asked,
        )

    tally = counts(recent)
    scored = tally.get(STATUS_SCORED, 0)
    lines = [
        f"The last {len(recent)} runs: {scored} scored, "
        f"{tally.get(STATUS_REJECTED, 0)} rejected by the guardrail, "
        f"{tally.get(STATUS_BROKEN, 0)} broken, "
        f"{tally.get(STATUS_SKIPPED, 0)} with no proposal at all.",
        f"That is {scored / len(recent) * 100:.0f}% of runs reaching a score.",
        "",
    ]

    grid = NicheGrid(recent)
    lines.append(
        f"Niches with a scored model: {grid.filled}. "
        f"Niches attempted: {len(grid.attempts)}."
    )
    best = max((entry.score for entry in recent if entry.status == STATUS_SCORED),
               default=0.0)
    lines.append(f"Best score in this window: {best:.4f} (top-5 + 0.001 x similarity).")
    lines.append("")

    found = faults(recent, pending_ideas, window=window,
                   harness_asks=harness_asks)
    if found:
        lines.append("## Faults in the machinery, most frequent first")
        lines += [f"  {fault.line()}" for fault in found]
    else:
        lines.append("## Faults in the machinery\n  none visible in this window")
    lines.append("")
    lines.append("## The hypotheses the researcher gave, most recent last")
    for entry in recent[-6:]:
        lines.append(f"  {entry.run_id} {entry.status}: {entry.hypothesis[:120]}")
    return "\n".join(lines), found


__all__ = ["DEFAULT_WINDOW", "Fault", "counts", "digest", "faults"]
