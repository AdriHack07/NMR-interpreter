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
import re
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

from ..data.schema import Record
from ..eval import evaluate as _eval_module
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
    leaderboard_lines,
    scorer_version_of,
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
from .crossover import (
    DEFAULT_COMPACT_CODE_CHARS,
    DEFAULT_MAX_CODE_CHARS,
    ParentModel,
    crossover_notes,
    format_crossover_prompt,
    select_parents,
)
from .ensemble import (
    PoolConfig,
    PoolStats,
    PooledPredictionsModel,
    default_pool_name,
    pool_prediction_files,
    resolve_prediction_path,
    select_notebook_entries,
)
from .predictions import RecordingModel, prediction_path, save_predictions
from .tuning import DEFAULT_TUNING_BUDGET_S, tune


@dataclass
class LoopPaths:
    train: Path
    validation: Path
    test: Path
    notebook: Path
    leaderboard: Path
    inbox: Path
    reports: Path
    predictions: Path | None = None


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
    #: Refuse to score if the active scorer is older than this version.
    #: None checks against `SCORER_VERSION` in `src/nmr/eval/evaluate.py`
    #: and the highest scorer version already in the notebook.
    min_scorer_version: int | None = None
    #: Wall-clock seconds allowed for inner-loop hyperparameter tuning per run.
    #: At least one trial always runs; further trials are skipped once another
    #: trial is projected to exceed this budget. 0 disables the cap.
    tuning_budget_s: float = DEFAULT_TUNING_BUDGET_S


class StaleScorerError(RuntimeError):
    """Raised when the running process would score with an outdated scorer."""


_SCORER_VERSION_RE = re.compile(r"^SCORER_VERSION\s*=\s*(\d+)", re.M)


def declared_scorer_version(roots: Sequence[Path] = ()) -> int:
    """Read `SCORER_VERSION` from the checked-out `src/nmr/eval/evaluate.py`.

    Reading the file on disk catches a long-running process whose in-memory
    scorer is older than the checked-out code (for instance after a `git pull`)
    as well as a stale installed package sitting ahead of the working copy.
    """
    candidates: list[Path] = [
        Path(__file__).resolve().parents[1] / "eval" / "evaluate.py",
    ]
    for root in roots:
        candidates.append(Path(root) / "src" / "nmr" / "eval" / "evaluate.py")
    module_file = getattr(_eval_module, "__file__", None)
    if module_file:
        candidates.append(Path(module_file))

    versions: list[int] = []
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            match = _SCORER_VERSION_RE.search(resolved.read_text())
        except OSError:
            continue
        if match:
            versions.append(int(match.group(1)))
    if versions:
        return max(versions)
    return int(getattr(_eval_module, "SCORER_VERSION", 1))


def _record_scorer_in_status(
    results_dir: Path, version: int, sanity_filter: bool
) -> None:
    """Note the active scorer version in `results/status.json` before tuning.

    `status.py` is protected, so this updates only the scorer fields while
    leaving every other field in `status.json` untouched.
    """
    import json

    status_path = results_dir / "status.json"
    data: dict = {}
    if status_path.exists():
        try:
            loaded = json.loads(status_path.read_text())
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError):
            data = {}
    data["scorer_version"] = version
    data["sanity_filter"] = bool(sanity_filter)
    try:
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    except OSError:
        pass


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
        #: Set by `run` when a batch stopped because the quota ran out, with
        #: the number of runs that were never started.
        self.quota_stop: QuotaExhausted | None = None
        self.runs_left: int = 0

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

    # -- scorer check --------------------------------------------------------

    def verify_scorer(self) -> int:
        """Return the active scorer version, or stop if the working copy is stale.

        Compares the scorer loaded in memory against `SCORER_VERSION` in the
        checked-out `src/nmr/eval/evaluate.py`, the highest scorer version
        already recorded in the notebook, and `config.min_scorer_version`.
        When the versions match, this does one small file read and returns
        quietly.
        """
        loaded = int(getattr(_eval_module, "SCORER_VERSION", 1))
        resolved_notebook = self.paths.notebook.resolve()
        roots = (
            [resolved_notebook.parents[1]]
            if len(resolved_notebook.parents) > 1
            else []
        )
        declared = declared_scorer_version(roots)
        notebook_max = max(
            (scorer_version_of(e) for e in self.notebook.scored()),
            default=0,
        )
        minimum = self.config.min_scorer_version or 0
        required = max(declared, notebook_max, minimum)
        if loaded < required:
            reasons: list[str] = []
            if loaded < declared:
                reasons.append(
                    f"the checked-out code declares scorer v{declared}"
                )
            if loaded < notebook_max:
                reasons.append(
                    f"the notebook already has runs scored with scorer "
                    f"v{notebook_max}"
                )
            if minimum and loaded < minimum:
                reasons.append(
                    f"this run requires at least scorer v{minimum}"
                )
            raise StaleScorerError(
                f"the working copy is stale: this run would score with "
                f"scorer v{loaded}, but {'; '.join(reasons)}. "
                "Update the working copy (git pull) and restart the loop "
                "instead of producing incomparable numbers."
            )
        return loaded

    def _announce_scorer(self, version: int) -> None:
        """State the scorer version before tuning starts, on the console
        and in `results/status.json`."""
        filter_state = "on" if self.config.sanity_filter else "off"
        print(f"  scorer: v{version} (sanity filter {filter_state})")
        _record_scorer_in_status(
            self.paths.notebook.parent, version, self.config.sanity_filter
        )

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

    def crossover_context(
        self,
        parents: tuple[ParentModel, ParentModel],
        *,
        max_code_chars: int = DEFAULT_MAX_CODE_CHARS,
        compact_code_chars: int = DEFAULT_COMPACT_CODE_CHARS,
        root: Path | None = None,
    ) -> Context:
        ctx = self.context(0, None)
        ctx.explore = False
        ctx.crossover_prompt = format_crossover_prompt(
            parents, max_code_chars=max_code_chars, root=root
        )
        ctx.crossover_compact_prompt = format_crossover_prompt(
            parents, max_code_chars=compact_code_chars, root=root
        )
        return ctx

    def crossover(
        self,
        model_names: Sequence[str] | None = None,
        *,
        distinct_niches: bool = False,
        confirmed_only: bool = False,
        max_code_chars: int = DEFAULT_MAX_CODE_CHARS,
        compact_code_chars: int = DEFAULT_COMPACT_CODE_CHARS,
    ) -> Entry:
        """Cross-breed two strong models from the notebook into one new model.

        Selects the two highest-scoring distinct models (or `model_names` when
        specified), hands their scores and source code to the researcher, and
        runs the resulting child through the same guardrails, tuning, scoring,
        prediction saving and notebook recording as a normal model run.
        """
        self.verify_scorer()
        if not getattr(self.researcher, "consumes_ideas", True):
            raise ResearcherFailed(
                f"{getattr(self.researcher, 'name', 'this researcher')} cannot "
                "run a crossover; use --researcher antigravity or gemini"
            )
        resolved_notebook = self.paths.notebook.resolve()
        root = (
            resolved_notebook.parents[1]
            if len(resolved_notebook.parents) > 1
            else None
        )
        parents = select_parents(
            self.notebook,
            model_names=model_names,
            distinct_niches=distinct_niches,
            confirmed_only=confirmed_only,
            root=root,
        )
        print(
            f"  cross-breeding {parents[0].model_name} "
            f"({parents[0].score:.4f}) + {parents[1].model_name} "
            f"({parents[1].score:.4f})"
        )
        ctx = self.crossover_context(
            parents,
            max_code_chars=max_code_chars,
            compact_code_chars=compact_code_chars,
            root=root,
        )
        return self.run_once(
            0,
            _context=ctx,
            _idea_source="crossover",
            _extra_notes=crossover_notes(parents),
        )

    def run_once(
        self,
        run_index: int = 0,
        *,
        _context: Context | None = None,
        _idea_source: str | None = None,
        _extra_notes: str = "",
    ) -> Entry:
        self.verify_scorer()
        started = time.time()
        idea = None
        if _context is None:
            if getattr(self.researcher, "consumes_ideas", True):
                idea = self.inbox.next_idea()
                if idea:
                    print(f"  working on your idea: {idea.title}")
            elif self.inbox.pending():
                print(
                    f"  {len(self.inbox.pending())} of your ideas are waiting for "
                    "a real researcher; this run uses the seed bank instead"
                )
            context = self.context(run_index, idea)
        else:
            context = _context
        idea_source = _idea_source or ("user" if idea else "agent")

        run_id = _run_id()
        try:
            proposal = self.researcher.propose(context)
        except QuotaExhausted as error:
            # Out of quota is not a failed run. It says nothing about the
            # researcher, the harness or the idea, so nothing is written to the
            # notebook and the idea stays in the inbox: the caller stops and
            # comes back when the window reopens.
            print(f"  out of quota: {_short(str(error))}")
            print(f"  the quota comes back at {error.when()}")
            if idea:
                print(f"  your idea stays in the inbox: {idea.title}")
            raise
        except Exception as error:  # noqa: BLE001 - a bad run must not stop the loop
            # No proposal is not the same as a broken model, and it must not
            # cost Adrien an idea: the idea stays in the inbox for the next run.
            reason = _short(str(error) if isinstance(error, ResearcherFailed)
                            else f"{type(error).__name__}: {error}")
            print(f"  no usable proposal: {reason}")
            if idea:
                print(f"  your idea stays in the inbox: {idea.title}")
            return self.notebook.append(
                Entry(
                    run_id=run_id,
                    hypothesis="(no proposal)",
                    model_name=f"{NO_PROPOSAL_PREFIX}{run_id}",
                    status=STATUS_BROKEN,
                    error=reason,
                    notes=_extra_notes,
                    researcher=getattr(self.researcher, "name", "unknown"),
                    idea_id=idea.slug if idea else None,
                    idea_source=idea_source,
                    duration_s=round(time.time() - started, 1),
                )
            )

        notes = proposal.notes.strip()
        if _extra_notes:
            notes = f"{notes} ({_extra_notes})" if notes else _extra_notes

        entry = Entry(
            run_id=run_id,
            hypothesis=proposal.hypothesis,
            model_name=proposal.model_name,
            status=STATUS_BROKEN,
            niche=proposal.niche,
            notes=notes,
            researcher=proposal.researcher or getattr(self.researcher, "name", "?"),
            idea_id=idea.slug if idea else None,
            idea_source=idea_source,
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

        scorer_version = self.verify_scorer()
        self._announce_scorer(scorer_version)
        train, validation, test = self.data()
        try:
            fitted = None
            space = getattr(model_class, "SEARCH_SPACE", None)
            if space and validation:
                budget_note = (
                    f", budget {self.config.tuning_budget_s:.0f}s"
                    if self.config.tuning_budget_s > 0
                    else ""
                )
                print(f"  tuning {len(space)} hyperparameters on "
                      f"{len(validation)} validation spectra "
                      f"(up to {self.config.trials} trials{budget_note})")
                result = tune(
                    model_class, train, validation, space,
                    trials=self.config.trials,
                    time_budget_s=self.config.tuning_budget_s,
                    sanity_filter=self.config.sanity_filter,
                    on_trial=lambda i, p, v: print(f"    trial {i}: {v:.4f} {p}"),
                )
                entry.hyperparameters = result.best_params
                entry.val_metrics = {
                    "objective": result.best_value,
                    "trials": float(result.trials),
                    "tuning_seconds": round(result.elapsed_s, 1),
                }
                fitted = result.best_model
                stopped = ", stopped at budget" if result.stopped_early else ""
                print(f"  best on validation: {result.best_value:.4f} "
                      f"({result.searcher}, {result.trials}/{self.config.trials} "
                      f"trials in {result.elapsed_s:.0f}s{stopped})")
            if fitted is None:
                fitted = model_class(**entry.hyperparameters)
                fitted.fit(train)
            recorder = RecordingModel(fitted)
            model = recorder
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
            reported_version = int(
                report.metrics.get("scorer_version", 1) or 1
            )
            if reported_version < scorer_version:
                raise StaleScorerError(
                    f"the working copy is stale: evaluate() returned scorer "
                    f"v{reported_version}, expected at least "
                    f"v{scorer_version}. Update the working copy (git pull) "
                    "and restart the loop."
                )
            entry.predictions_path = str(
                self._save_predictions(
                    entry.run_id, entry.model_name, scored_on, recorder, fitted
                )
            )
            entry.strata = report.strata
            entry.test_metrics = report.metrics
            entry.status = STATUS_SCORED
            self._append_leaderboard(entry)
        except StaleScorerError:
            raise
        except Exception:  # noqa: BLE001 - a broken model must not stop the loop
            entry.error = traceback.format_exc(limit=3)[-600:]
            print(f"  the model failed while running:\n{entry.error}")

        return self._finish(entry, idea, started)

    def run(self, on_run: Callable[[Entry], None] | None = None) -> list[Entry]:
        """Every run in turn. `on_run` is called as each one finishes.

        A quota refusal stops the batch there and then: the runs left are
        reported with the time the quota comes back, so the same command can be
        asked for again afterwards. `self.quota_stop` holds the refusal.
        """
        entries = []
        self.quota_stop = None
        self.runs_left = 0
        for index in range(self.config.runs):
            print(f"run {index + 1} of {self.config.runs} "
                  f"({getattr(self.researcher, 'name', '?')})")
            started = time.time()
            try:
                entry = self.run_once(index)
            except QuotaExhausted as error:
                self.quota_stop = error
                self.runs_left = self.config.runs - index
                print(f"  stopping the batch: {self.runs_left} of "
                      f"{self.config.runs} runs not started. Nothing was "
                      "recorded for them and no idea was used.")
                break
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
        scorer_version = self.verify_scorer()
        self._announce_scorer(scorer_version)
        discover()
        model_class = get_model(model_name)
        train, _validation, test = self.data()
        fitted = model_class(**previous.hyperparameters)
        fitted.fit(train)
        recorder = RecordingModel(fitted)
        model = recorder
        print(f"  confirming {model_name} on all {len(test)} frozen test spectra")
        report = evaluate(model, test, dataset_name=Path(self.paths.test).stem,
                          known_skeletons=self.known_skeletons(),
                          sanity_filter=self.config.sanity_filter)
        reported_version = int(report.metrics.get("scorer_version", 1) or 1)
        if reported_version < scorer_version:
            raise StaleScorerError(
                f"the working copy is stale: evaluate() returned scorer "
                f"v{reported_version}, expected at least v{scorer_version}. "
                "Update the working copy (git pull) and restart the loop."
            )
        run_id = _run_id()
        pred_path = self._save_predictions(
            run_id, model_name, test, recorder, fitted
        )
        entry = Entry(
            run_id=run_id,
            hypothesis=previous.hypothesis,
            model_name=model_name,
            status=STATUS_SCORED,
            niche=previous.niche,
            notes=f"confirmation of the {previous.test_spectra}-spectrum "
                  f"sample scored on {previous.timestamp}",
            researcher=previous.researcher,
            hyperparameters=previous.hyperparameters,
            code_path=previous.code_path,
            predictions_path=str(pred_path),
            test_metrics=report.metrics,
            test_spectra=len(test),
            confirmed=True,
        )
        self.notebook.append(entry)
        self._append_leaderboard(entry)
        return entry

    def pool(
        self,
        sources: Sequence[str | Path] | None = None,
        *,
        top_n: int = 0,
        name: str | None = None,
        weights: Sequence[float] | None = None,
        config: PoolConfig | None = None,
        align: str = "intersection",
        output_path: str | Path | None = None,
        score: bool = True,
        confirmed_only: bool = False,
    ) -> tuple[Path, PoolStats, Entry | None]:
        """Pool the saved guesses of several models into one consensus top-5 list.

        `sources` may mix saved `.jsonl` prediction paths and model names from
        the notebook; alternatively, `top_n` selects the top `N` distinct
        scored models with saved guesses. When `score` is True, the pooled
        guesses are evaluated through the unchanged scorer and written to the
        notebook (and leaderboard if every spectrum in the evaluation set is
        covered). When `score` is False, only the pooled guesses file is
        written — pure arithmetic with no datasets loaded.
        """
        resolved_notebook = self.paths.notebook.resolve()
        root = (
            resolved_notebook.parents[1]
            if len(resolved_notebook.parents) > 1
            else None
        )
        pred_paths: list[Path] = []
        source_models: list[str] = []

        if sources:
            named_models: list[str] = []
            resolved_items: list[tuple[str, str | Path]] = []
            for item in sources:
                candidate_path = resolve_prediction_path(item, root)
                if candidate_path.is_file():
                    resolved_items.append(("file", candidate_path))
                else:
                    named_models.append(str(item))
                    resolved_items.append(("model", str(item)))
            selected_by_name: dict[str, Entry] = {}
            if named_models:
                selected_entries = select_notebook_entries(
                    self.notebook,
                    model_names=named_models,
                    confirmed_only=confirmed_only,
                    root=root,
                )
                selected_by_name = {
                    e.model_name: e for e in selected_entries
                }
            for kind, value in resolved_items:
                if kind == "file":
                    path = Path(value)
                    pred_paths.append(path)
                    source_models.append(path.stem)
                else:
                    entry_match = selected_by_name[str(value)]
                    pred_paths.append(
                        resolve_prediction_path(
                            entry_match.predictions_path or "", root
                        )
                    )
                    source_models.append(entry_match.model_name)
        elif top_n > 0:
            entries = select_notebook_entries(
                self.notebook,
                top_n=top_n,
                confirmed_only=confirmed_only,
                root=root,
            )
            for item in entries:
                pred_paths.append(
                    resolve_prediction_path(item.predictions_path or "", root)
                )
                source_models.append(item.model_name)
        else:
            raise ValueError(
                "pass at least two models or prediction files to pool, "
                "or set top_n >= 2"
            )

        run_id = _run_id()
        ensemble_name = name or default_pool_name(source_models)
        out_path = (
            Path(output_path)
            if output_path is not None
            else prediction_path(self._predictions_dir(), run_id, ensemble_name)
        )
        cfg = config or PoolConfig()
        pooled, stats, written = pool_prediction_files(
            pred_paths,
            output_path=out_path,
            weights=weights,
            config=cfg,
            align=align,
            model_names=source_models,
        )
        assert written is not None
        print(
            f"  pooled {stats.n_models} models across {stats.n_spectra} spectra "
            f"(top-1 agreement {stats.top1_agreement_rate * 100:.1f}%): {written}"
        )
        if not score:
            return written, stats, None

        scorer_version = self.verify_scorer()
        self._announce_scorer(scorer_version)
        started = time.time()
        _train, _validation, eval_records = self.data()
        scored_on = [r for r in eval_records if r.record_id in pooled]
        if not scored_on:
            raise ValueError(
                "none of the pooled spectrum ids match the evaluation records"
            )
        model = PooledPredictionsModel(
            pooled,
            scored_on,
            name=ensemble_name,
            source_models=stats.source_models,
            weights=weights,
            config=cfg,
        )
        print(
            f"  scoring pooled guesses {ensemble_name} on {len(scored_on)} "
            + (
                "spectra (full set)"
                if len(scored_on) == len(eval_records)
                and not self.config.test_limit
                else f"of {len(eval_records)} spectra"
            )
        )
        report = evaluate(
            model,
            scored_on,
            dataset_name="pooled",
            known_skeletons=self.known_skeletons(),
            sanity_filter=self.config.sanity_filter,
        )
        reported_version = int(report.metrics.get("scorer_version", 1) or 1)
        if reported_version < scorer_version:
            raise StaleScorerError(
                f"the working copy is stale: evaluate() returned scorer "
                f"v{reported_version}, expected at least v{scorer_version}. "
                "Update the working copy (git pull) and restart the loop."
            )
        confirmed = (
            len(scored_on) == len(eval_records)
            and not self.config.test_limit
        )
        hyperparams = asdict(cfg)
        if weights is not None:
            hyperparams["weights"] = [float(w) for w in weights]
        entry = Entry(
            run_id=run_id,
            hypothesis=(
                f"Consensus pool of {stats.n_models} models: "
                f"{', '.join(stats.source_models)}"
            ),
            model_name=ensemble_name,
            status=STATUS_SCORED,
            niche=("pooled_predictions", "smiles", "ensemble"),
            notes=(
                f"pooled {stats.n_models} models "
                f"({', '.join(stats.source_models)}); "
                f"top-1 agreement {stats.top1_agreement_rate * 100:.1f}%"
            ),
            researcher="ensemble",
            hyperparameters=hyperparams,
            predictions_path=str(written),
            test_metrics=report.metrics,
            strata=report.strata,
            test_spectra=len(scored_on),
            confirmed=confirmed,
            duration_s=round(time.time() - started, 1),
        )
        self.notebook.append(entry)
        self._append_leaderboard(entry)
        return written, stats, entry

    # -- helpers --------------------------------------------------------------

    def _predictions_dir(self) -> Path:
        return self.paths.predictions or (
            self.paths.notebook.parent / "predictions"
        )

    def _save_predictions(
        self,
        run_id: str,
        model_name: str,
        records: Sequence[Record],
        recorder: RecordingModel,
        model,
    ) -> Path:
        path = prediction_path(self._predictions_dir(), run_id, model_name)
        recorded = (
            recorder.recorded
            if len(recorder.recorded) == len(records)
            else None
        )
        save_predictions(
            path,
            records,
            recorded,
            model=model,
            sanity_filter=self.config.sanity_filter,
            already_normalised=recorded is not None,
        )
        print(f"  saved guesses: {path}")
        return path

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
        version = scorer_version_of(entry)
        comparable = [
            e for e in self.notebook.scored()
            if scorer_version_of(e) == version
        ]
        best = max((e.score for e in comparable), default=0.0)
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


__all__ = [
    "LoopConfig",
    "LoopPaths",
    "ResearchLoop",
    "StaleScorerError",
    "declared_scorer_version",
    "default_paths",
]
