#!/usr/bin/env python3
"""Run the research loop.

    python scripts/run_agent.py --runs 1                  # picks what it can use
    python scripts/run_agent.py --researcher antigravity  # your Google AI Pro
    python scripts/run_agent.py --researcher gemini       # a Gemini API key
    python scripts/run_agent.py --researcher scripted     # no key, seed bank

The researcher writes one model per run, the harness scores it, and the result
lands in results/notebook.jsonl. Ideas in ideas/inbox.md are taken first, and
each one gets a plain-language report in ideas/reports/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent.loop import LoopConfig, ResearchLoop, default_paths  # noqa: E402
from nmr.agent.notebook import NicheGrid, Notebook, leaderboard_lines  # noqa: E402
from nmr.agent.researcher import (  # noqa: E402
    DEFAULT_AGY_TIMEOUT,
    build_researcher,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--researcher", default="auto",
                        choices=["auto", "antigravity", "gemini", "scripted"])
    parser.add_argument("--model", default=None,
                        help="which Gemini model the researcher is")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--researcher-timeout", type=float, default=None,
                        help="seconds to wait for one proposal "
                             "(antigravity default: %d)" % DEFAULT_AGY_TIMEOUT)
    parser.add_argument("--trials", type=int, default=6,
                        help="hyperparameter trials per experiment")
    parser.add_argument("--test-limit", type=int, default=0,
                        help="score on only the first N test spectra")
    parser.add_argument("--search-sample", type=int, default=0,
                        help="score each search run on a fixed random sample of "
                             "N test spectra instead of all of them; confirm "
                             "anything promising with --confirm")
    parser.add_argument("--confirm", metavar="MODEL", default=None,
                        help="re-score a model on the whole frozen test set "
                             "and exit")
    parser.add_argument("--explore-every", type=int, default=5,
                        help="every Nth run aims at a weak or empty niche")
    parser.add_argument("--status", action="store_true",
                        help="print the leaderboard and niche grid, then exit")
    args = parser.parse_args(argv)

    paths = default_paths(ROOT)

    if args.status:
        notebook = Notebook(paths.notebook)
        print("Leaderboard\n" + leaderboard_lines(notebook, 10))
        print("\nBest in each niche\n" + NicheGrid(notebook.entries()).summary())
        pending = [i.title for i in __import__(
            "nmr.agent.inbox", fromlist=["Inbox"]).Inbox(paths.inbox).pending()]
        print("\nYour ideas waiting: " + (", ".join(pending) if pending else "none"))
        return 0

    for path in (paths.train, paths.test):
        if not path.exists():
            print(f"missing {path}; run scripts/build_datasets.py first")
            return 1

    loop = ResearchLoop(
        researcher=build_researcher(args.researcher, args.model,
                                    args.researcher_timeout),
        paths=paths,
        config=LoopConfig(
            runs=args.runs,
            trials=args.trials,
            test_limit=args.test_limit,
            explore_every=args.explore_every,
            search_sample=args.search_sample,
        ),
    )
    if args.confirm:
        entry = loop.confirm(args.confirm)
        print(f"{entry.model_name}: top5={entry.test_metrics.get('top5', 0):.4f} "
              f"tanimoto={entry.test_metrics.get('mean_best_of_5_tanimoto', 0):.3f} "
              f"on all {entry.test_spectra} frozen test spectra")
        return 0

    entries = loop.run()
    scored = [e for e in entries if e.status == "scored"]
    print(f"\n{len(scored)} of {len(entries)} runs produced a score")
    for entry in scored:
        print(f"  {entry.model_name}: top5={entry.test_metrics.get('top5', 0):.4f} "
              f"tanimoto={entry.test_metrics.get('mean_best_of_5_tanimoto', 0):.3f}"
              + ("" if entry.confirmed
                 else f" (sample of {entry.test_spectra}; confirm with "
                      f"--confirm {entry.model_name})"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
