"""The idea inbox.

Adrien writes ideas in plain language in `ideas/inbox.md`. One idea per `##`
heading, with an unchecked box:

    ## [ ] Try telling the model which protons couple to which

    The J values say which hydrogens are neighbours. Maybe the model should be
    given that as a graph rather than as numbers in a list.

The loop takes his ideas before its own. When an idea has been tried, the box
is ticked, a line is added saying what happened, and a plain-language report is
written to `ideas/reports/<slug>.md`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^##\s*(?:\[(?P<box>[ xX])\]\s*)?(?P<title>.+?)\s*$")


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
        """His ideas come first, oldest first."""
        pending = self.pending()
        return pending[0] if pending else None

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


__all__ = ["Idea", "Inbox", "slugify", "write_report"]
