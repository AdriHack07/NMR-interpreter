#!/usr/bin/env python3
"""Run the research loop until you stop it.

On the machine that holds the Google sign-in:

    source .venv/bin/activate
    caffeinate -i python scripts/run_forever.py

That is the whole command. It does experiments one after another, asks the
researcher for new ideas as the queue empties, every fifth cycle asks it to fix
the harness instead, and after every cycle pushes the results (status, notebook,
leaderboard, reports, end of the console log) to the `research-status` branch so the project can see how it is going without you
pasting anything.

It does not stop on its own:

  * a run that fails is written to the notebook and the next one starts;
  * quota running out is a wait, not an end: when the refusal states when the
    window reopens, it waits until then, and only when it does not does the
    wait start at --quota-wait and double up to --max-quota-wait;
  * Ctrl-C finishes the step in flight and saves its state. Start it again with
    the same command and it carries on. Nothing is lost and nothing is
    rewritten.

Two things it cannot do: apply a harness patch (that is you typing `git apply`)
and commit anything but the results.

    python scripts/run_forever.py --status-only   # push the results so far
    python scripts/run_forever.py --cycles 3      # a short test
    python scripts/run_forever.py --no-publish    # don't touch the remote
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent import status  # noqa: E402
from nmr.agent.driver import (  # noqa: E402
    AlreadyRunning,
    Driver,
    DriverConfig,
    DriverState,
)
from nmr.agent.loop import LoopConfig, default_paths  # noqa: E402
from nmr.agent.researcher import DEFAULT_AGY_TIMEOUT, build_researcher  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--researcher", default="auto",
                        choices=["auto", "antigravity", "gemini", "scripted"])
    parser.add_argument("--model", default=None,
                        help="which Gemini model the researcher is")
    parser.add_argument("--researcher-timeout", type=float, default=None,
                        help="seconds to wait for one answer "
                             "(antigravity default: %d)" % DEFAULT_AGY_TIMEOUT)
    parser.add_argument("--cycles", type=int, default=0,
                        help="stop after this many cycles (default: never)")
    parser.add_argument("--harness-every", type=int, default=5,
                        help="every Nth cycle asks for a harness fix instead of "
                             "a model; 0 turns harness runs off")
    parser.add_argument("--harness-after-failures", type=int, default=3,
                        help="also ask for a harness fix after this many "
                             "failures in a row")
    parser.add_argument("--refill-below", type=int, default=2,
                        help="ask for new ideas when the researcher's own queue "
                             "falls below this many")
    parser.add_argument("--refill-count", type=int, default=3,
                        help="how many ideas one refill may add; 0 turns the "
                             "refill off")
    parser.add_argument("--quota-wait", type=float, default=900.0,
                        help="seconds to wait the first time quota runs out "
                             "WHEN the refusal does not say when it clears; "
                             "it then doubles up to --max-quota-wait. A stated "
                             "reset time is always used instead")
    parser.add_argument("--max-quota-wait", type=float, default=7200.0)
    parser.add_argument("--pause", type=float, default=5.0,
                        help="seconds between cycles")
    parser.add_argument("--trials", type=int, default=6,
                        help="hyperparameter trials per experiment")
    parser.add_argument("--search-sample", type=int, default=4000,
                        help="score each run on a fixed random sample of N test "
                             "spectra instead of all 38,918; 0 scores on all of "
                             "them, which takes about half an hour a run")
    parser.add_argument("--explore-every", type=int, default=5,
                        help="every Nth model run aims at a weak or empty niche")
    parser.add_argument("--branch", default=status.DEFAULT_BRANCH,
                        help="branch the results are pushed to")
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--no-publish", action="store_true",
                        help="write the status file but do not push it")
    parser.add_argument("--status-only", action="store_true",
                        help="push the results already on disk and exit, "
                             "without running anything")
    args = parser.parse_args(argv)

    state = DriverState.load(ROOT / "results/driver_state.json")

    if args.status_only:
        result = status.report(ROOT, asdict(state), push=not args.no_publish,
                               branch=args.branch, remote=args.remote)
        print((ROOT / "results/status.md").read_text())
        print(result)
        return 0

    paths = default_paths(ROOT)
    for path in (paths.train, paths.test):
        if not path.exists():
            print(f"missing {path}; run scripts/build_datasets.py first")
            return 1

    driver = Driver(
        researcher=build_researcher(args.researcher, args.model,
                                   args.researcher_timeout),
        root=ROOT,
        config=DriverConfig(
            harness_every=args.harness_every,
            harness_after_failures=args.harness_after_failures,
            refill_below=args.refill_below,
            refill_count=args.refill_count,
            quota_wait=args.quota_wait,
            max_quota_wait=args.max_quota_wait,
            pause=args.pause,
            max_cycles=args.cycles,
            publish=not args.no_publish,
            branch=args.branch,
            remote=args.remote,
        ),
        loop_config=LoopConfig(
            runs=1,
            trials=args.trials,
            explore_every=args.explore_every,
            search_sample=args.search_sample,
        ),
    )
    try:
        with status.console_log(ROOT):
            driver.run()
    except AlreadyRunning as error:
        print(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
