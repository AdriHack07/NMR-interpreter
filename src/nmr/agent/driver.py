"""The driver: the loop that never stops on its own.

`scripts/run_agent.py --runs 5` does five experiments and exits. This does
experiments until it is stopped, and that is the whole difference that matters:
the researcher is a Gemini model with its own quota, so the thing to optimise
is never leaving it idle, and never losing a run to something stupid.

One cycle is one of three things:

  * a **model run** — the loop as it already works: idea, hypothesis, code,
    guardrails, tuning, one score, notebook entry;
  * a **harness run** — the researcher is shown the notebook's own faults and
    asked to fix the machinery. Every `harness_every` cycles, or early when
    runs keep failing, because a run of failures is usually the machinery and
    not the ideas. It writes a patch and applies nothing;
  * an **idea refill** — the researcher is shown what just happened and asked
    for two or three new ideas, which go into the inbox under a marker of
    their own. Adrien's ideas are still taken first, always. This is what makes
    the loop self-feeding: nobody has to write the next idea.

What it survives, because an unattended loop is judged on what it does badly:

  * a model that crashes, code that is rejected, a researcher that answers
    nonsense — all already written to the notebook by the inner loop;
  * `agy` timing out or dying;
  * quota running out: it waits and retries, with the wait doubling up to a
    cap, instead of exiting. Quota comes back; a stopped loop does not;
  * being stopped. Ctrl-C finishes the step in flight, writes its state and
    exits. Starting it again resumes from that state. Nothing is ever
    rewritten: the notebook and the leaderboard are append-only files and the
    driver only ever appends to them through the same code a manual run uses.

What it cannot do, by construction:

  * apply a harness patch. Only Adrien types `git apply`.
  * commit or push anything but the results. The only code here that touches
    the remote is `status.publish`, which assembles its commit from a fixed
    list of result files.
"""

from __future__ import annotations

import json
import os
import signal
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import meta, status
from .inbox import Inbox
from .loop import LoopConfig, ResearchLoop, default_paths
from .notebook import Notebook, STATUS_SCORED, STATUS_SKIPPED
from .researcher import QuotaExhausted, ResearcherFailed, _extract_json

MODEL_RUN = "model"
HARNESS_RUN = "harness"


@dataclass
class DriverConfig:
    #: Every Nth cycle is a harness run instead of a model run. 0 turns harness
    #: runs off entirely.
    harness_every: int = 5
    #: ... and so is the cycle after this many failures in a row, whenever that
    #: comes first. A streak of failures is evidence about the harness.
    harness_after_failures: int = 3
    #: Ask for new ideas once the researcher's own queue falls below this.
    #: Adrien's ideas are not counted: his are taken first anyway, and the
    #: point of the refill is that the loop never waits for him.
    refill_below: int = 2
    #: How many ideas one refill may add.
    refill_count: int = 3
    #: First wait after the quota runs out, in seconds, and the cap it doubles
    #: up to. A five-hour AI Pro window is the thing being waited out.
    quota_wait: float = 900.0
    max_quota_wait: float = 7200.0
    #: Added to a stated reset time before trying again, so the first call
    #: after the window reopens is not a minute early.
    quota_margin: float = 120.0
    #: A stated reset time longer than this is not believed, and the doubling
    #: guess is used instead. A five-hour window plus a weekly cap cannot
    #: honestly be more than a few days.
    max_stated_reset: float = 7 * 24 * 3600.0
    #: Breather between cycles, mostly so a pathological fast-failure loop
    #: cannot spin.
    pause: float = 5.0
    #: 0 = until stopped.
    max_cycles: int = 0
    #: Push the results after every cycle.
    publish: bool = True
    branch: str = status.DEFAULT_BRANCH
    remote: str = "origin"


@dataclass
class DriverState:
    """Everything needed to carry on after a stop. Written after every step."""

    started: str = ""
    cycles: int = 0
    model_runs: int = 0
    harness_runs: int = 0
    scored_runs: int = 0
    failure_streak: int = 0
    quota_pauses: int = 0
    #: When the quota is expected back, while the driver is waiting for it.
    quota_resets_at: str | None = None
    ideas_added: int = 0
    proposals_accepted: int = 0
    last_kind: str = ""
    last_step_at: str = ""
    last_error: str | None = None
    stopped_at: str | None = None
    stop_reason: str | None = None
    history: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "DriverState":
        if not Path(path).exists():
            return cls(started=_now())
        try:
            data = json.loads(Path(path).read_text())
        except (json.JSONDecodeError, OSError):
            return cls(started=_now())
        known = {f for f in cls.__dataclass_fields__}
        state = cls(**{k: v for k, v in data.items() if k in known})
        if not state.started:
            state.started = _now()
        return state

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2,
                                         sort_keys=True) + "\n")

    def note(self, line: str, keep: int = 40) -> None:
        self.history.append(f"{_now()} {line}")
        del self.history[:-keep]


class AlreadyRunning(RuntimeError):
    """Another driver holds the lock in this repository."""


class Driver:
    def __init__(
        self,
        researcher,
        root: Path,
        config: DriverConfig | None = None,
        loop_config: LoopConfig | None = None,
    ) -> None:
        self.researcher = researcher
        self.root = Path(root)
        self.config = config or DriverConfig()
        self.paths = default_paths(self.root)
        self.loop = ResearchLoop(researcher, self.paths,
                                 loop_config or LoopConfig(runs=1))
        self.harness_paths = meta.default_harness_paths(self.root)
        self.state_path = self.root / "results/driver_state.json"
        self.lock_path = self.root / "results/driver.lock"
        self.state = DriverState.load(self.state_path)
        self._stop = False
        self._stop_reason = ""

    # -- being stopped -------------------------------------------------------

    def request_stop(self, reason: str = "asked to stop") -> None:
        if self._stop:  # a second Ctrl-C means now, not after this step
            raise KeyboardInterrupt(reason)
        self._stop = True
        self._stop_reason = reason
        print(f"\n  {reason}: finishing the step in flight, then stopping. "
              "Press Ctrl-C again to stop at once.")

    def _install_signals(self) -> None:
        def handler(number, _frame):  # pragma: no cover - signals in a test
            self.request_stop(f"signal {signal.Signals(number).name}")

        for name in ("SIGINT", "SIGTERM"):
            try:
                signal.signal(getattr(signal, name), handler)
            except (ValueError, AttributeError, OSError):
                pass  # not the main thread, or no such signal here

    def sleep(self, seconds: float) -> None:
        """Wait, but notice a stop within five seconds of being asked."""
        deadline = time.time() + seconds
        while time.time() < deadline and not self._stop:
            time.sleep(min(5.0, max(0.0, deadline - time.time())))

    # -- the lock ------------------------------------------------------------

    def acquire_lock(self) -> None:
        """One driver per repository. Two would write the same notebook and
        hand the same idea to two researchers."""
        if self.lock_path.exists():
            try:
                holder = json.loads(self.lock_path.read_text())
                pid = int(holder.get("pid", 0))
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                pid = 0
            if pid and _alive(pid):
                raise AlreadyRunning(
                    f"a driver is already running in this repository "
                    f"(process {pid}, started {holder.get('started', '?')}). "
                    f"Stop it, or delete {self.lock_path} if you are sure it "
                    "is gone."
                )
            print(f"  clearing a stale lock from process {pid or 'unknown'}")
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path.write_text(json.dumps(
            {"pid": os.getpid(), "started": _now()}) + "\n")

    def release_lock(self) -> None:
        try:
            self.lock_path.unlink(missing_ok=True)
        except OSError:
            pass

    # -- what this cycle is --------------------------------------------------

    def next_kind(self) -> str:
        every = self.config.harness_every
        streak = self.config.harness_after_failures
        if not hasattr(self.researcher, "generate"):
            return MODEL_RUN  # the seed bank cannot be asked for a patch
        if streak and self.state.failure_streak >= streak:
            return HARNESS_RUN
        if every and self.state.cycles and self.state.cycles % every == 0:
            return HARNESS_RUN
        return MODEL_RUN

    # -- one cycle -----------------------------------------------------------

    def model_run(self) -> str:
        # A quota refusal comes back out of `run_once` as QuotaExhausted and
        # writes no entry: it is not a failure, so the failure streak, the
        # run count and the idea queue are all left exactly as they were.
        entry = self.loop.run_once(run_index=self.state.model_runs)
        self.state.model_runs += 1
        if entry.status == STATUS_SCORED:
            self.state.scored_runs += 1
            self.state.failure_streak = 0
        else:
            self.state.failure_streak += 1
        return (f"{entry.model_name}: {entry.status}"
                + (f" ({entry.error[:80]})" if entry.error else ""))

    def harness_run(self) -> str:
        run = meta.HarnessRun(self.researcher, self.root, self.harness_paths)
        proposal, verdict = run.propose()
        self.state.harness_runs += 1
        if proposal is None:
            self.state.failure_streak += 1
            return "no harness proposal: " + "; ".join(verdict.reasons)[:120]
        if verdict.ok:
            self.state.proposals_accepted += 1
            self.state.failure_streak = 0
            return (f"harness change {proposal.change_id} passed review and is "
                    "waiting for Adrien; nothing was applied")
        self.state.failure_streak += 1
        return (f"harness change {proposal.change_id} rejected: "
                + "; ".join(verdict.reasons)[:120])

    def refill_ideas(self) -> str:
        """Ask the researcher for the next ideas, so the queue feeds itself."""
        generate = getattr(self.researcher, "generate", None)
        if generate is None or self.config.refill_count <= 0:
            return ""
        inbox = Inbox(self.paths.inbox)
        waiting = len(inbox.pending_by_author("agent"))
        if waiting >= self.config.refill_below:
            return ""
        answer = generate(self.refill_prompt(inbox))
        try:
            data = _extract_json(answer)
        except (json.JSONDecodeError, ValueError):
            raise ResearcherFailed("the researcher's new ideas were not JSON")
        raw = data.get("ideas") or []
        ideas = [
            (str(item.get("title", "")), str(item.get("why", "")))
            for item in raw if isinstance(item, dict)
        ]
        added = inbox.add_ideas(
            ideas,
            source=getattr(self.researcher, "name", "the researcher"),
            limit=self.config.refill_count,
        )
        self.state.ideas_added += len(added)
        return f"new ideas: {', '.join(added)}" if added else ""

    def refill_prompt(self, inbox: Inbox) -> str:
        notebook = Notebook(self.paths.notebook)
        entries = notebook.entries()
        last = entries[-1] if entries else None
        digest_text, _faults = meta.HarnessRun(
            None, self.root, self.harness_paths).digest()
        from .notebook import NicheGrid, leaderboard_lines
        from .researcher import ZERO_FLOOR

        grid = NicheGrid(entries)
        titles = [idea.title for idea in inbox.pending()]
        tried = [f"  {e.model_name} ({e.status}): {e.hypothesis[:100]}"
                 for e in entries[-10:]]
        return "\n".join([
            "You are the researcher on a project that predicts a molecule's "
            "structure from its 1H NMR spectrum. You are not being asked for a "
            "model right now. You are being asked what to try next.",
            "",
            "## The one thing that cannot work",
            ZERO_FLOOR,
            "",
            "## What has been tried lately",
            "\n".join(tried) or "  nothing yet",
            "",
            "## Where things stand",
            leaderboard_lines(notebook, 5),
            "",
            "## Best model in each niche",
            grid.summary(),
            "",
            "## What the notebook says is going wrong",
            digest_text,
            "",
            "## The last run",
            (f"{last.model_name}: {last.status}"
             + (f", error: {last.error[:200]}" if last and last.error else "")
             + (f", hypothesis: {last.hypothesis[:200]}" if last else ""))
            if last else "  nothing yet",
            "",
            "## Ideas already in the queue, which you must not repeat",
            "\n".join(f"  - {title}" for title in titles) or "  none",
            "",
            f"Write up to {self.config.refill_count} new ideas worth trying. "
            "Each one must be something a model could be built from, must be "
            "able to emit a molecule nobody showed it, and must be different "
            "from everything above. Say it in two or three sentences of plain "
            "language, as you would to a chemist who is not an ML researcher: "
            "these go into his inbox and he reads them.",
            "",
            "Reply with one JSON object and nothing else:",
            '{"ideas": [{"title": "one line", "why": "two or three sentences: '
            'what to try and what you expect"}]}',
        ])

    def cycle(self) -> str:
        kind = self.next_kind()
        print(f"\ncycle {self.state.cycles + 1} ({kind} run, "
              f"{getattr(self.researcher, 'name', '?')})")
        started = time.time()
        outcome = (self.model_run() if kind == MODEL_RUN else self.harness_run())
        print(f"  {outcome}")
        try:
            refilled = self.refill_ideas()
            if refilled:
                print(f"  {refilled}")
                outcome += f"; {refilled}"
        except (ResearcherFailed, RuntimeError) as error:
            if isinstance(error, QuotaExhausted):
                raise
            print(f"  no new ideas this cycle: {error}")
        self.state.cycles += 1
        self.state.last_kind = kind
        self.state.last_step_at = _now()
        self.state.note(f"{kind}: {outcome}")
        print(f"  cycle done in {time.time() - started:.0f}s")
        return outcome

    # -- the whole thing -----------------------------------------------------

    def run(self) -> DriverState:
        self._install_signals()
        self.acquire_lock()
        self.state.stopped_at = None
        self.state.stop_reason = None
        wait = self.config.quota_wait
        print(f"driver started; {self.state.cycles} cycles already in the "
              f"notebook. Stop it with Ctrl-C.")
        try:
            while not self._stop:
                if (self.config.max_cycles
                        and self.state.cycles >= self.config.max_cycles):
                    self._stop_reason = (
                        f"reached the {self.config.max_cycles} cycles asked for")
                    break
                try:
                    self.cycle()
                    wait = self.config.quota_wait  # it worked; reset the wait
                    self.state.last_error = None
                except QuotaExhausted as error:
                    self.state.quota_pauses += 1
                    self.state.last_error = f"out of quota: {_line(str(error))}"
                    # The refusal usually states when the window reopens, so
                    # wait exactly that long. Only when it does not is the
                    # doubling guess used, and the guess keeps doubling only
                    # while nothing states a time.
                    stated = error.resets_in_s
                    if stated is not None and stated > self.config.max_stated_reset:
                        print(f"  the refusal says the quota returns in "
                              f"{stated / 3600:.0f} h, which is too long to "
                              "believe; waiting the usual way instead.")
                        stated = None
                    if stated is not None:
                        sleep_for = stated + self.config.quota_margin
                        self.state.quota_resets_at = _stamp(error.resets_at)
                        print(f"  out of quota until {error.when()}. Waiting "
                              "until then; nothing is lost.")
                        self.state.note(
                            f"out of quota until {self.state.quota_resets_at}")
                    else:
                        sleep_for = wait
                        self.state.quota_resets_at = None
                        print(f"  out of quota, and the refusal did not say "
                              f"when it clears. Waiting {wait / 60:.0f} "
                              "minutes and trying again; nothing is lost.")
                        self.state.note(
                            f"out of quota, waiting {wait / 60:.0f} min")
                        wait = min(wait * 2, self.config.max_quota_wait)
                    self.report()
                    self.sleep(sleep_for)
                    self.state.quota_resets_at = None
                    continue
                except KeyboardInterrupt:
                    raise
                except Exception as error:  # noqa: BLE001 - it must not die
                    self.state.last_error = _line(
                        f"{type(error).__name__}: {error}")
                    self.state.failure_streak += 1
                    self.state.cycles += 1
                    self.state.note(f"survived: {self.state.last_error}")
                    print("  the cycle failed, the driver did not:\n"
                          + traceback.format_exc(limit=2))
                self.report()
                self.sleep(self.config.pause)
        except KeyboardInterrupt:
            self._stop_reason = "stopped at the keyboard"
        finally:
            self.state.stopped_at = _now()
            self.state.stop_reason = (self._stop_reason
                                      or "stopped for no stated reason")
            self.state.note(f"stopped: {self.state.stop_reason}")
            self.report()
            self.release_lock()
            print(f"\ndriver stopped: {self.state.stop_reason}. "
                  f"{self.state.cycles} cycles, {self.state.scored_runs} scored "
                  f"runs, {self.state.ideas_added} ideas written, "
                  f"{self.state.proposals_accepted} harness changes waiting for "
                  "you. Start it again with the same command to carry on.")
        return self.state

    def report(self) -> str:
        """Write the state and the status file, and push the results."""
        self.state.save(self.state_path)
        result = status.report(
            self.root,
            asdict(self.state),
            push=self.config.publish,
            branch=self.config.branch,
            remote=self.config.remote,
            message=f"status after {self.state.cycles} cycles",
        )
        if self.config.publish:
            print(f"  {result}")
        return result


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _stamp(when: float | None) -> str | None:
    """A moment in the future as a local timestamp, for the status file."""
    if when is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(when))


def _line(text: str, limit: int = 200) -> str:
    cleaned = " ".join((text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "\u2026"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


__all__ = [
    "AlreadyRunning",
    "Driver",
    "DriverConfig",
    "DriverState",
    "HARNESS_RUN",
    "MODEL_RUN",
]
