"""The outer loop: one experiment, start to finish, unattended.

For each run:

  1. Take the next idea from Adrien's inbox. If there is none, and this is an
     exploration run, aim at an empty or weak niche. Otherwise let the
     researcher pick.
  2. Ask the researcher for a model: a hypothesis plus a Python module.
  3. Check the code against the guardrails. Reject it rather than import
     anything that touches the frozen test set or the machine.
  4. Write it into src/nmr/models/experiments/ and import it.
  5. Tune its hyperparameters on the validation split (inner loop).
  6. Score it once on the frozen test set.
  7. Write the notebook entry, the leaderboard line, and — for one of Adrien's
     ideas — a plain-language report.

A failure at any step is written to the notebook too. A run that produces
nothing teaches the next run something.
"""

from __future__ import annotations

import random
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from ..data.schema import Record
from ..eval.evaluate import evaluate, training_skeletons
from ..registry import discover, experiments_dir, get_model
from ..representations.inputs import available_inputs
from ..representations.outputs import available_outputs
from . import guardrails
from .inbox import Idea, Inbox, write_report
from .notebook import (
    Entry,
    NicheGrid,
    Notebook,
    STATUS_BROKEN,
    STATUS_REJECTED,
    STATUS_SCORED,
    STATUS_SKIPPED,
    leaderboard_lines,
)

#: Model name given to a run that never got a proposal, so it is a real name in
#: the notebook rather than "-", and is never offered back as "already used".
NO_PROPOSAL_PREFIX = "no_proposal_"

#: Model families the niche grid counts as "could be tried". `family` is a
#: free-text label on the proposal, so this list only exists to work out which
#: cells of the grid are still empty and say so in the prompt.
FAMILIES = (
    "generative", "transformer", "gnn", "rules", "search", "hybrid",
)
from .researcher import (
    Context,
    Proposal,
    QuotaExhausted,
    Researcher,
    ResearcherFailed,
)
from .tuning import tune


@dataclass
class LoopPaths:
    train: Path
    validation: Path
    test: Path
    notebook: Path
    leaderboard: Path
    inbox: Path
    reports: Path


@dataclass
class LoopConfig:
    runs: int = 1
    trials: int = 6
    test_limit: int = 0  # 0 = the whole frozen test set
    explore_every: int = 5
    commit: bool = False
    #: Score each search run on this many test spectra instead of all 38,918.
    #: Scoring the whole frozen set takes about half an hour, which is longer
    #: than writing and tuning the model; a fixed sample makes runs comparable
    #: to each other, and anything that looks good is confirmed on the full set
    #: afterwards. 0 keeps scoring every run on everything.
    search_sample: int = 0
    #: Fixed, so every run is scored on the same sample.
    sample_seed: int = 20261222
    #: The hard chemistry filter of `nmr.chem.sanity`, applied by the scorer to
    #: every candidate before it is ranked. Off reproduces scorer v2 exactly,
    #: which is how the filter's effect on a model is measured.
    sanity_filter: bool = True


class ResearchLoop:
    def __init__(
        self,
        researcher: Researcher,
        paths: LoopPaths,
        config: LoopConfig | None = None,
    ) -> None:
        self.researcher = researcher
        self.paths = paths
        self.config = config or LoopConfig()
        self.notebook = Notebook(paths.notebook)
        self.inbox = Inbox(paths.inbox)
        self._train: list[Record] | None = None
        self._validation: list[Record] | None = None
        self._test: list[Record] | None = None
        self._sample: list[Record] | None = None
        self._known: set[str] | None = None

    # -- data, loaded once ---------------------------------------------------

    def data(self) -> tuple[list[Record], list[Record], list[Record]]:
        from ..data.schema import load_records

        if self._train is None:
            self._train = load_records(self.paths.train)
            self._validation = (
                load_records(self.paths.validation)
                if Path(self.paths.validation).exists()
                else []
            )
            self._test = load_records(self.paths.test)
            if self.config.test_limit:
                # A truncated test set is a different test set: the frozen file
                # is ordered by source, so the first N spectra are all
                # NMRTrans and none of them are NMRShiftDB2. Runs scored this
                # way are marked unconfirmed and kept off the leaderboard.
                self._test = self._test[: self.config.test_limit]
        return self._train, self._validation or [], self._test or []

    def known_skeletons(self) -> set[str]:
        """The 2D skeletons the model was trained on, so the scorer can report
        how many of its candidates are molecules it had never seen."""
        if self._known is None:
            train, _validation, _test = self.data()
            self._known = training_skeletons(train)
        return self._known

    def test_for_search(self, test: list[Record]) -> list[Record]:
        """The spectra one search run is scored on: a fixed random sample when
        `search_sample` is set, otherwise the whole frozen test set."""
        n = self.config.search_sample
        if not n or n >= len(test):
            return test
        if self._sample is None:
            rng = random.Random(self.config.sample_seed)
            self._sample = rng.sample(test, n)
        return self._sample

    # -- one run -------------------------------------------------------------

    def context(self, run_index: int, idea: Idea | None) -> Context:
        entries = self.notebook.entries()
        grid = NicheGrid(entries, explore_every=self.config.explore_every)
        recent = entries[-5:]
        untried = grid.untried_combinations(
            available_inputs(), available_outputs(), FAMILIES
        )
        return Context(
            leaderboard=leaderboard_lines(self.notebook),
            niches=grid.summary(),
            weakest="\n".join(
                f"  {' x '.join(niche)}: {score:.4f}"
                for niche, score in grid.weakest()
            ) or "  nothing scored yet",
            untried=[" x ".join(niche) for niche in untried[:12]],
            recent="\n".join(
                f"  {e.model_name}: {e.status}"
                + (f" ({_short(e.error)})" if e.error else "")
                for e in recent
            ) or "  nothing yet",
            idea=idea.text if idea else None,
            explore=grid.should_explore(run_index) and idea is None,
            inputs=list(available_inputs()),
            outputs=list(available_outputs()),
            already_used_names=sorted(
                name for name in self.notebook.tried_model_names()
                if name and not name.startswith(NO_PROPOSAL_PREFIX)
            ),
        )

    def run_once(self, run_index: int = 0) -> Entry:
        started = time.time()
        idea = None
        if getattr(self.researcher, "consumes_ideas", True):
            idea = self.inbox.next_idea()
            if idea:
                print(f"  working on your idea: {idea.title}")
        elif self.inbox.pending():
            print(f"  {len(self.inbox.pending())} of your ideas are waiting for "
                  "a real researcher; this run uses the seed bank instead")
        context = self.context(run_index, idea)

        run_id = _run_id()
        try:
            proposal = self.researcher.propose(context)
        except Exception as error:  # noqa: BLE001 - a bad run must not stop the loop
            # No proposal is not the same as a broken model, and it must not
            # cost Adrien an idea: the idea stays in the inbox for the next run.
            status = (STATUS_SKIPPED if isinstance(error, QuotaExhausted)
                      else STATUS_BROKEN)
            reason = _short(f"{type(error).__name__}: {error}"
                            if not isinstance(error, (QuotaExhausted, ResearcherFailed))
                            else str(error))
            print(f"  no usable proposal: {reason}")
            if idea:
                print(f"  your idea stays in the inbox: {idea.title}")
            return self.notebook.append(
                Entry(
                    run_id=run_id,
                    hypothesis="(no proposal)",
                    model_name=f"{NO_PROPOSAL_PREFIX}{run_id}",
                    status=status,
                    error=reason,
                    researcher=getattr(self.researcher, "name", "unknown"),
                    idea_id=idea.slug if idea else None,
                    idea_source="user" if idea else "agent",
                    duration_s=round(time.time() - started, 1),
                )
            )

        entry = Entry(
            run_id=run_id,
            hypothesis=proposal.hypothesis,
            model_name=proposal.model_name,
            status=STATUS_BROKEN,
            niche=proposal.niche,
            notes=proposal.notes,
            researcher=proposal.researcher or getattr(self.researcher, "name", "?"),
            idea_id=idea.slug if idea else None,
            idea_source="user" if idea else "agent",
        )

        verdict = guardrails.check(proposal.code)
        if not verdict:
            entry.status = STATUS_REJECTED
            entry.error = verdict.reason
            print(f"  rejected: {verdict.reason}")
            return self._finish(entry, idea, started)

        path = self._write_module(proposal)
        entry.code_path = str(path)

        try:
            discover()
            model_class = get_model(proposal.model_name)
        except Exception as error:  # noqa: BLE001 - whatever the module did
            entry.error = f"the module did not import: {error}"
            print(f"  {entry.error}")
            return self._finish(entry, idea, started)

        train, validation, test = self.data()
        try:
            space = getattr(model_class, "SEARCH_SPACE", None)
            if space and validation:
                print(f"  tuning {len(space)} hyperparameters on "
                      f"{len(validation)} validation spectra")
                result = tune(
                    model_class, train, validation, space,
                    trials=self.config.trials,
                    on_trial=lambda i, p, v: print(f"    trial {i}: {v:.4f} {p}"),
                )
                entry.hyperparameters = result.best_params
                entry.val_metrics = {"objective": result.best_value,
                                     "trials": float(result.trials)}
                print(f"  best on validation: {result.best_value:.4f} "
                      f"({result.searcher})")
            model = model_class(**entry.hyperparameters)
            model.fit(train)
            scored_on = self.test_for_search(test)
            entry.test_spectra = len(scored_on)
            entry.confirmed = (len(scored_on) == len(test)
                               and not self.config.test_limit)
            print(f"  scoring on {len(scored_on)} "
                  + ("frozen test spectra" if entry.confirmed
                     else f"of the {len(test)} frozen test spectra"))
            report = evaluate(model, scored_on,
                              dataset_name=Path(self.paths.test).stem,
                              known_skeletons=self.known_skeletons(),
                              sanity_filter=self.config.sanity_filter)
            entry.strata = report.strata
            entry.test_metrics = report.metrics
            entry.status = STATUS_SCORED
            self._append_leaderboard(entry)
        except Exception:  # noqa: BLE001 - a broken model must not stop the loop
            entry.error = traceback.format_exc(limit=3)[-600:]
            print(f"  the model failed while running:\n{entry.error}")

        return self._finish(entry, idea, started)

    def run(self, on_run: Callable[[Entry], None] | None = None) -> list[Entry]:
        """Every run in turn. `on_run` is called as each one finishes."""
        entries = []
        for index in range(self.config.runs):
            print(f"run {index + 1} of {self.config.runs} "
                  f"({getattr(self.researcher, 'name', '?')})")
            started = time.time()
            entry = self.run_once(index)
            entries.append(entry)
            print(f"  {entry.model_name}: {entry.status} "
                  f"in {time.time() - started:.0f}s")
            if on_run:
                on_run(entry)
        return entries

    def confirm(self, model_name: str) -> Entry:
        """Re-score a model that looked good on the sample, on the whole frozen
        test set, and write a confirmed entry for it."""
        previous = next(
            (e for e in reversed(self.notebook.scored())
             if e.model_name == model_name),
            None,
        )
        if previous is None:
            raise ValueError(f"{model_name} has never been scored")
        discover()
        model_class = get_model(model_name)
        train, _validation, test = self.data()
        model = model_class(**previous.hyperparameters)
        model.fit(train)
        print(f"  confirming {model_name} on all {len(test)} frozen test spectra")
        report = evaluate(model, test, dataset_name=Path(self.paths.test).stem,
                          known_skeletons=self.known_skeletons(),
                          sanity_filter=self.config.sanity_filter)
        entry = Entry(
            run_id=_run_id(),
            hypothesis=previous.hypothesis,
            model_name=model_name,
            status=STATUS_SCORED,
            niche=previous.niche,
            notes=f"confirmation of the {previous.test_spectra}-spectrum "
                  f"sample scored on {previous.timestamp}",
            researcher=previous.researcher,
            hyperparameters=previous.hyperparameters,
            code_path=previous.code_path,
            test_metrics=report.metrics,
            test_spectra=len(test),
            confirmed=True,
        )
        self.notebook.append(entry)
        self._append_leaderboard(entry)
        return entry

    # -- helpers --------------------------------------------------------------

    def _write_module(self, proposal: Proposal) -> Path:
        directory = experiments_dir()
        directory.mkdir(parents=True, exist_ok=True)
        init = directory / "__init__.py"
        if not init.exists():
            init.write_text('"""Models written by the research loop."""\n')
        path = directory / f"{proposal.model_name}.py"
        path.write_text(proposal.code if proposal.code.endswith("\n")
                        else proposal.code + "\n")
        return path

    def _append_leaderboard(self, entry: Entry) -> None:
        """One line per model scored on the whole frozen test set.

        A run scored on a sample or on `--test-limit` is not written here: the
        leaderboard file had 200-spectrum, 2,000-spectrum and 38,918-spectrum
        rows side by side, with nothing to tell them apart. The notebook keeps
        every run either way, marked `confirmed: false`, and `--confirm NAME`
        re-scores one on everything.
        """
        import json

        if not entry.confirmed:
            return
        self.paths.leaderboard.parent.mkdir(parents=True, exist_ok=True)
        with self.paths.leaderboard.open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "timestamp": entry.timestamp,
                        "name": entry.model_name,
                        "niche": list(entry.niche or ()),
                        "confirmed": entry.confirmed,
                        "hyperparameters": entry.hyperparameters,
                        **entry.test_metrics,
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    def _finish(self, entry: Entry, idea: Idea | None,
                started: float | None = None) -> Entry:
        if started is not None and not entry.duration_s:
            entry.duration_s = round(time.time() - started, 1)
        self.notebook.append(entry)
        if not idea:
            return entry
        if entry.status != STATUS_SCORED:
            # A run that never reached a score tells us nothing about the idea,
            # so the box stays unticked and the next run picks it up again.
            print(f"  your idea stays in the inbox: {idea.title} "
                  f"({entry.status})")
            return entry
        best = max((e.score for e in self.notebook.scored()), default=0.0)
        report = write_report(self.paths.reports, idea, entry,
                              baseline_top5=max(0.0, best - 0.001))
        self.inbox.mark_done(idea, _outcome_line(entry))
        print(f"  report for you: {report}")
        return entry


def _short(text: str | None, limit: int = 160) -> str:
    """A reason short enough to keep in the notebook and quote in the next
    prompt. A full command line, prompt included, used to go in here, so every
    failure made the following prompt bigger than the one that failed."""
    cleaned = " ".join((text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "\u2026"


def _outcome_line(entry: Entry) -> str:
    if entry.status != STATUS_SCORED:
        return f"did not get to a score ({entry.status})"
    metrics = entry.test_metrics
    return (
        f"top-5 {metrics.get('top5', 0.0) * 100:.1f}%, closest guess "
        f"{metrics.get('mean_best_of_5_tanimoto', 0.0):.2f} similar"
    )


def _run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def default_paths(root: Path) -> LoopPaths:
    return LoopPaths(
        train=root / "data/processed/train_experimental.parquet",
        validation=root / "data/processed/val_experimental.parquet",
        test=root / "data/processed/test_experimental.parquet",
        notebook=root / "results/notebook.jsonl",
        leaderboard=root / "results/leaderboard.jsonl",
        inbox=root / "ideas/inbox.md",
        reports=root / "ideas/reports",
    )


__all__ = ["LoopConfig", "LoopPaths", "ResearchLoop", "default_paths"]
