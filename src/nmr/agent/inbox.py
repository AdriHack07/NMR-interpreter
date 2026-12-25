"""The idea inbox.

Adrien writes ideas in plain language in `ideas/inbox.md`. One idea per `##`
heading, with an unchecked box:

    ## [ ] Try telling the model which protons couple to which

    The J values say which hydrogens are neighbours. Maybe the model should be
    given that as a graph rather than as numbers in a list.

The loop takes his ideas before its own. When an idea has been tried, the box
is ticked, a line is added saying what happened, and a plain-language report is
written to `ideas/reports/<slug>.md`.

The researcher writes ideas here too, so an unattended driver never runs out of
things to try. Its ideas carry a marker line and are always taken *after* every
one of Adrien's, however old they are.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

HEADING = re.compile(r"^##\s*(?:\[(?P<box>[ xX])\]\s*)?(?P<title>.+?)\s*$")

#: First body line of an idea the researcher wrote itself. Adrien's own ideas
#: have no marker, which is what keeps them first in the queue: an unattended
#: driver refills the inbox between runs and would otherwise bury them.
AGENT_MARKER = "_From the researcher"


@dataclass
class Idea:
    slug: str
    title: str
    body: str
    done: bool
    line_number: int

    @property
    def text(self) -> str:
        return f"{self.title}\n\n{self.body}".strip()

    @property
    def author(self) -> str:
        """"user" or "agent". The marker is written by `add_ideas`."""
        return "agent" if self.body.lstrip().startswith(AGENT_MARKER) else "user"


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug[:60] or "idea"


class Inbox:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def ideas(self) -> list[Idea]:
        if not self.path.exists():
            return []
        lines = self.path.read_text().splitlines()
        found: list[Idea] = []
        current: dict | None = None
        body: list[str] = []
        for number, line in enumerate(lines):
            match = HEADING.match(line)
            if match:
                if current is not None:
                    found.append(_build(current, body))
                current = {
                    "title": match.group("title"),
                    "box": match.group("box"),
                    "line_number": number,
                }
                body = []
            elif current is not None:
                body.append(line)
        if current is not None:
            found.append(_build(current, body))
        return found

    def pending(self) -> list[Idea]:
        return [idea for idea in self.ideas() if not idea.done]

    def next_idea(self) -> Idea | None:
        """His ideas come first, oldest first; then the researcher's own."""
        pending = self.pending()
        mine = [idea for idea in pending if idea.author == "user"]
        return (mine or pending)[0] if pending else None

    def pending_by_author(self, author: str) -> list[Idea]:
        return [idea for idea in self.pending() if idea.author == author]

    def add_ideas(
        self,
        ideas: Sequence[tuple[str, str]],
        source: str = "the researcher",
        limit: int = 3,
    ) -> list[str]:
        """Append ideas the researcher wrote, skipping ones already here.

        Returns the titles actually written. Duplicates are matched on the
        slug, so the driver asking for ideas after every run does not fill the
        inbox with twenty rewordings of the same sentence.
        """
        known = {slugify(idea.title) for idea in self.ideas()}
        fresh: list[tuple[str, str]] = []
        for title, body in ideas:
            title = " ".join(str(title).split())[:120]
            if not title:
                continue
            slug = slugify(title)
            if slug in known:
                continue
            known.add(slug)
            fresh.append((title, " ".join(str(body).split())))
            if len(fresh) >= limit:
                break
        if not fresh:
            return []
        stamp = time.strftime("%Y-%m-%d %H:%M")
        block = []
        for title, body in fresh:
            block += [
                "",
                f"## [ ] {title}",
                "",
                f"{AGENT_MARKER}, {source}, {stamp}._",
                "",
                body or "(no reasoning given)",
            ]
        existing = self.path.read_text() if self.path.exists() else ""
        if existing and not existing.endswith("\n"):
            existing += "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(existing + "\n".join(block) + "\n")
        return [title for title, _ in fresh]

    def mark_done(self, idea: Idea, outcome: str) -> None:
        """Tick the box and note the outcome underneath the heading."""
        if not self.path.exists():
            return
        lines = self.path.read_text().splitlines()
        if idea.line_number >= len(lines):
            return
        match = HEADING.match(lines[idea.line_number])
        if not match:
            return
        lines[idea.line_number] = f"## [x] {match.group('title')}"
        note = f"_Tried: {outcome}_"
        lines.insert(idea.line_number + 1, "")
        lines.insert(idea.line_number + 2, note)
        self.path.write_text("\n".join(lines) + "\n")


def _build(current: dict, body: list[str]) -> Idea:
    title = current["title"]
    return Idea(
        slug=slugify(title),
        title=title,
        body="\n".join(body).strip(),
        done=(current["box"] or " ").lower() == "x",
        line_number=current["line_number"],
    )


# --------------------------------------------------------------------------
# Reports back to Adrien, in plain language
# --------------------------------------------------------------------------

def write_report(
    directory: str | Path,
    idea: Idea | None,
    entry,
    baseline_top5: float = 0.0,
    baseline_tanimoto: float = 0.24,
) -> Path:
    """One short page per experiment, written for someone who is not an ML
    researcher: what was tried, what happened, what it means, what is next."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{entry.timestamp}-{idea.slug if idea else entry.model_name}.md"
    path = directory / name

    metrics = entry.test_metrics or {}
    top5 = metrics.get("top5")
    top1 = metrics.get("top1")
    tanimoto = metrics.get("mean_best_of_5_tanimoto")

    lines = [f"# {idea.title if idea else entry.hypothesis}", ""]
    if idea:
        lines += [f"Your idea, run on {entry.timestamp[:8]}.", ""]
    lines += ["## What was tried", "", entry.hypothesis, ""]
    if entry.notes:
        lines += [entry.notes, ""]

    lines += ["## What happened", ""]
    if entry.status != "scored":
        lines += [
            f"It did not get as far as a score: {entry.status}."
            + (f" {entry.error}" if entry.error else ""),
            "",
            "Nothing is wrong with the idea itself — the code written for it "
            "did not run. It stays in the inbox notes so it can be tried again "
            "a different way.",
            "",
        ]
    else:
        lines += [
            f"Out of every spectrum in the frozen test set, the right molecule "
            f"was the model's first guess {_percent(top1)} of the time, and was "
            f"somewhere in its five guesses {_percent(top5)} of the time.",
            "",
            f"When it was wrong, its closest guess was {_similarity(tanimoto)} "
            "to the real molecule.",
            "",
        ]
        if top5 is not None and top5 > baseline_top5:
            lines.append(
                f"That beats everything tried so far, which was stuck at "
                f"{_percent(baseline_top5)}."
            )
        elif tanimoto is not None and tanimoto > baseline_tanimoto:
            lines.append(
                "Still no exact hits, but its wrong answers are closer to the "
                f"truth than before ({_similarity(tanimoto)} against "
                f"{_similarity(baseline_tanimoto)})."
            )
        else:
            lines.append(
                "No better than what we already had. That is a real answer "
                "too: it rules the approach out at this size."
            )
        lines.append("")
        lines += _filter_lines(metrics)

    lines += [
        "## Details, if you want them",
        "",
        f"- Model: `{entry.model_name}`",
        f"- Spectrum given to it as: {entry.niche[0] if entry.niche else 'unknown'}",
        f"- Molecule written as: {entry.niche[1] if entry.niche else 'unknown'}",
        f"- Settings: {entry.hyperparameters or 'defaults'}",
        f"- Researcher: {entry.researcher}",
        "",
    ]
    path.write_text("\n".join(lines))
    return path


#: Plain names for the sanity rules, for a report Adrien reads.
_FILTER_NAMES = {
    "wrong_formula": "had the wrong molecular formula",
    "radical": "were radicals rather than molecules",
    "net_charge": "carried a charge the formula does not",
    "forbidden_element": "used an element that is not in the formula",
    "disconnected": "were two separate molecules in one answer",
    "hetero_chain": "had an impossible chain of oxygens or nitrogens",
    "strained_ring": "put a triple bond or an allene in a ring too small for it",
    "anti_bredt": "had a double bond at a bridgehead, which cannot be made",
    "no_protons": "had no hydrogens at all",
    "downfield_without_cause": "had nothing that could produce the signals "
                              "seen past 6.5 ppm",
    "unparseable": "were not readable as a molecule",
    "integration_mismatch": "disagreed with the reported integration",
    "too_few_environments": "had fewer kinds of proton than there are signals",
}


def _filter_lines(metrics: dict) -> list[str]:
    """What the chemistry filter deleted, in plain language.

    A model that leans on structures that cannot exist shows up here and
    nowhere else a non-specialist would read.
    """
    if not metrics.get("sanity_filter"):
        return []
    reasons = metrics.get("filter_reasons") or {}
    deleted = metrics.get("filtered_candidates") or 0
    sane = metrics.get("sane_candidate_rate")
    if not deleted:
        return ["## Chemistry check", "",
                "Every molecule it proposed was chemically possible. Nothing "
                "was thrown away.", ""]
    lines = ["## Chemistry check", "",
             f"{_percent(sane)} of the molecules it proposed were chemically "
             f"possible. The other {deleted:,} were deleted before scoring:",
             ""]
    for rule, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {count:,} {_FILTER_NAMES.get(rule, rule)}")
    lines += ["",
              "A deleted guess is a wasted one out of five, so this is worth "
              "fixing in the model rather than in the filter.", ""]
    return lines


def _percent(value: float | None) -> str:
    if value is None:
        return "an unknown share"
    if value == 0:
        return "0%"
    if value < 0.01:
        return f"{value * 100:.2f}%"
    return f"{value * 100:.1f}%"


def _similarity(value: float | None) -> str:
    if value is None:
        return "unmeasured"
    if value >= 0.85:
        return f"almost the same molecule ({value:.2f} similarity)"
    if value >= 0.6:
        return f"clearly related ({value:.2f} similarity)"
    if value >= 0.35:
        return f"loosely related ({value:.2f} similarity)"
    return f"not much like it ({value:.2f} similarity)"


__all__ = ["AGENT_MARKER", "Idea", "Inbox", "slugify", "write_report"]
