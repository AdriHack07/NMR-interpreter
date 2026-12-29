#!/usr/bin/env python3
"""Run the research loop.

    python scripts/run_agent.py --runs 1                  # picks what it can use
    python scripts/run_agent.py --researcher antigravity  # your Google AI Pro
    python scripts/run_agent.py --researcher gemini       # a Gemini API key
    python scripts/run_agent.py --researcher scripted     # no key, seed bank
    python scripts/run_agent.py --crossover               # cross-breed top 2 models

A harness run asks the same researcher to fix the machinery instead of
proposing a model. It writes a patch and a plain-language page and applies
nothing:

    python scripts/run_agent.py --harness-status          # the faults so far
    python scripts/run_agent.py --harness-run             # ask for a change
    python scripts/run_agent.py --harness-applied <id>    # after you apply it
    python scripts/run_agent.py --harness-effect <id>     # did it help?

The researcher writes one model per run, the harness scores it, and the result
lands in results/notebook.jsonl. Ideas in ideas/inbox.md are taken first, and
each one gets a plain-language report in ideas/reports/.

After every run the results are pushed to the `research-status` branch, so they
can be read without anyone pasting them. --no-publish turns that off. Runs with
the scripted researcher are for developing the loop and only push with
--publish.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent import status  # noqa: E402
from nmr.agent.loop import LoopConfig, ResearchLoop, default_paths  # noqa: E402
from nmr.agent.notebook import NicheGrid, Notebook, leaderboard_lines  # noqa: E402
from nmr.agent.researcher import (  # noqa: E402
    DEFAULT_AGY_TIMEOUT,
    QuotaExhausted,
    ScriptedResearcher,
    build_researcher,
)
from nmr.agent.tuning import DEFAULT_TUNING_BUDGET_S  # noqa: E402


#: Exit code for "stopped because the quota ran out". It is not a failure:
#: nothing is wrong with the harness, the model or the idea, and the same
#: command works again once the window reopens.
QUOTA_EXIT_CODE = 7


def harness(args, paths) -> int:
    """The harness runs: digest, propose, mark applied, measure."""
    from nmr.agent import meta

    harness_paths = meta.default_harness_paths(ROOT)
    notebook = Notebook(paths.notebook)

    if args.harness_status:
        text, faults = meta.HarnessRun(None, ROOT, harness_paths).digest()
        print(text)
        print(f"\n{len(faults)} fault{'' if len(faults) == 1 else 's'} a harness "
              "run could be asked to fix")
        return 0

    if args.harness_applied:
        data = meta.mark_applied(
            harness_paths.proposals / args.harness_applied, notebook)
        print(f"{data['change_id']} marked as applied after "
              f"{data['runs_before']} runs. Measure it later with "
              f"--harness-effect {data['change_id']}")
        return 0

    if args.harness_effect:
        print(meta.effect(harness_paths.proposals / args.harness_effect, notebook))
        return 0

    run = meta.HarnessRun(
        build_researcher(args.researcher, args.model, args.researcher_timeout),
        ROOT,
        harness_paths,
        run_tests=not args.harness_skip_tests,
    )
    from nmr.agent.researcher import ResearcherFailed

    try:
        proposal, verdict = run.propose()
    except QuotaExhausted as error:
        print(f"out of quota, so no harness run happened: {error}")
        print(f"The quota comes back at {error.when()}. "
              "Nothing was recorded; ask for the same run again then.")
        return QUOTA_EXIT_CODE
    except (ResearcherFailed, RuntimeError) as error:
        print(f"no harness proposal: {error}")
        return 1
    if proposal is None:
        print("; ".join(verdict.reasons))
        return 1
    directory = harness_paths.proposals / proposal.change_id
    print(f"\n{proposal.title}")
    print(f"  cites: {', '.join(verdict.cited) or 'nothing'}")
    print(f"  touches: {', '.join(verdict.files) or 'nothing'}")
    print(f"  tests: {verdict.tests}")
    if verdict.ok:
        print(f"\nAccepted for your review. Read "
              f"{directory.relative_to(ROOT)}/explanation.md, then apply it with:"
              f"\n  git apply {(directory / 'patch.diff').relative_to(ROOT)}"
              f"\n  python -m pytest -q"
              f"\n  python scripts/run_agent.py --harness-applied {proposal.change_id}")
        return 0
    print("\nRejected, and nothing was changed:")
    for reason in verdict.reasons:
        print(f"  - {reason}")
    print(f"Kept as a record in {directory.relative_to(ROOT)}")
    return 1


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
    parser.add_argument("--tuning-budget", type=float,
                        default=DEFAULT_TUNING_BUDGET_S,
                        help="wall-clock seconds for hyperparameter tuning "
                             "per run (0 = unlimited)")
    parser.add_argument("--test-limit", type=int, default=0,
                        help="score on only the first N test spectra")
    parser.add_argument("--search-sample", type=int, default=0,
                        help="score each search run on a fixed random sample of "
                             "N test spectra instead of all of them; confirm "
                             "anything promising with --confirm")
    parser.add_argument("--confirm", metavar="MODEL", default=None,
                        help="re-score a model on the whole frozen test set "
                             "and exit")
    parser.add_argument("--crossover", action="store_true",
                        help="run a crossover experiment: hand the researcher "
                             "the code and scores of the two best models in "
                             "the notebook and ask for one model combining "
                             "what worked in both")
    parser.add_argument("--crossover-models", nargs=2,
                        metavar=("MODEL_A", "MODEL_B"), default=None,
                        help="cross-breed two specific scored models from the "
                             "notebook instead of picking the top two "
                             "automatically")
    parser.add_argument("--crossover-distinct-niches", action="store_true",
                        help="when auto-selecting crossover parents, require "
                             "the second parent to come from a different niche")
    parser.add_argument("--pool", nargs="+", metavar="MODEL_OR_FILE",
                        default=None,
                        help="pool the saved guesses of two or more models "
                             "(notebook model names or .jsonl files) into one "
                             "consensus top-5 list")
    parser.add_argument("--pool-top", type=int, default=0, metavar="N",
                        help="pool the saved guesses of the top N distinct "
                             "scored models in the notebook")
    parser.add_argument("--pool-name", default=None,
                        help="name for the pooled ensemble run")
    parser.add_argument("--pool-out", default=None,
                        help="where to write the pooled guesses .jsonl file")
    parser.add_argument("--pool-weights", nargs="+", type=float, default=None,
                        help="optional per-model weights matching --pool")
    parser.add_argument("--pool-score", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="score the pooled guesses with the fixed scorer "
                             "(default on); --no-pool-score only writes the "
                             "pooled guesses file")
    parser.add_argument("--sanity-filter", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="apply the hard chemistry filter to every "
                             "candidate before ranking (default on); "
                             "--no-sanity-filter scores as scorer v2 did")
    parser.add_argument("--explore-every", type=int, default=5,
                        help="every Nth run aims at a weak or empty niche")
    parser.add_argument("--harness-run", action="store_true",
                        help="ask the researcher to improve the harness itself: "
                             "writes a patch and an explanation under harness/"
                             "proposals/ and applies nothing")
    parser.add_argument("--harness-status", action="store_true",
                        help="print what the notebook says is going wrong, the "
                             "same digest a harness run is given")
    parser.add_argument("--harness-applied", metavar="ID", default=None,
                        help="record that you applied a proposed harness change, "
                             "so its effect can be measured from here on")
    parser.add_argument("--harness-effect", metavar="ID", default=None,
                        help="compare the runs after an applied harness change "
                             "with the runs before it")
    parser.add_argument("--harness-skip-tests", action="store_true",
                        help="review a harness patch without running the test "
                             "suite in the scratch copy (faster, weaker)")
    parser.add_argument("--status", action="store_true",
                        help="print the leaderboard and niche grid, then exit")
    parser.add_argument("--publish", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="push the results to the status branch after every "
                             "run (default: yes, except for the scripted "
                             "researcher)")
    parser.add_argument("--branch", default=status.DEFAULT_BRANCH,
                        help="branch the results are pushed to")
    parser.add_argument("--remote", default="origin")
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

    if (args.harness_status or args.harness_run or args.harness_applied
            or args.harness_effect):
        return harness(args, paths)

    if (args.pool or args.pool_top) and not args.pool_score:
        return pool_command(args, paths)

    for path in (paths.train, paths.test):
        if not path.exists():
            print(f"missing {path}; run scripts/build_datasets.py first")
            return 1

    with status.console_log(ROOT):
        if args.pool or args.pool_top:
            return pool_command(args, paths)
        return research(args, paths)


def pool_command(args, paths) -> int:
    """Pool saved guesses from several models, optionally scoring the result."""
    loop = ResearchLoop(
        researcher=ScriptedResearcher(),
        paths=paths,
        config=LoopConfig(
            test_limit=args.test_limit,
            sanity_filter=args.sanity_filter,
        ),
    )
    written, stats, entry = loop.pool(
        args.pool,
        top_n=args.pool_top,
        name=args.pool_name,
        weights=args.pool_weights,
        output_path=args.pool_out,
        score=args.pool_score,
    )
    if entry is not None:
        m = entry.test_metrics
        print(
            f"{entry.model_name}: top5_2d={m.get('top5_2d', 0.0):.4f} "
            f"top5={m.get('top5', 0.0):.4f} "
            f"tanimoto={m.get('mean_best_of_5_tanimoto', 0.0):.3f} "
            f"on {entry.test_spectra} spectra "
            + ("(confirmed)" if entry.confirmed else "(sample, not confirmed)")
        )
        if args.publish:
            print("  " + status.report(ROOT, branch=args.branch,
                                       remote=args.remote))
    else:
        print(
            f"wrote pooled guesses for {stats.n_spectra} spectra "
            f"({stats.n_models} models, top-1 agreement "
            f"{stats.top1_agreement_rate * 100:.1f}%) to {written}"
        )
    return 0


def research(args, paths) -> int:
    """The runs themselves, or one confirmation, published as they finish."""
    researcher = build_researcher(args.researcher, args.model,
                                  args.researcher_timeout)
    publish = (args.publish if args.publish is not None
               else getattr(researcher, "name", "") != "scripted")

    def push(_entry=None) -> None:
        if publish:
            print("  " + status.report(ROOT, branch=args.branch,
                                       remote=args.remote))

    try:
        return run_loop(args, paths, researcher, push)
    except QuotaExhausted as error:
        # A single run (a crossover or a confirmation) that never got an
        # answer. No traceback: nothing broke.
        print(quota_message(error, 0, args))
        push()
        return QUOTA_EXIT_CODE
    except (Exception, KeyboardInterrupt):  # Ctrl-C included: say why it stopped, then stop
        traceback.print_exc()
        push()
        raise


def run_loop(args, paths, researcher, push) -> int:
    loop = ResearchLoop(
        researcher=researcher,
        paths=paths,
        config=LoopConfig(
            runs=args.runs,
            trials=args.trials,
            test_limit=args.test_limit,
            explore_every=args.explore_every,
            search_sample=args.search_sample,
            sanity_filter=args.sanity_filter,
            tuning_budget_s=args.tuning_budget,
        ),
    )
    if args.confirm:
        entry = loop.confirm(args.confirm)
        push(entry)
        print(f"{entry.model_name}: top5={entry.test_metrics.get('top5', 0):.4f} "
              f"tanimoto={entry.test_metrics.get('mean_best_of_5_tanimoto', 0):.3f} "
              f"on all {entry.test_spectra} frozen test spectra")
        return 0

    if args.crossover or args.crossover_models:
        entry = loop.crossover(
            model_names=args.crossover_models,
            distinct_niches=args.crossover_distinct_niches,
        )
        push(entry)
        if entry.status == "scored":
            m = entry.test_metrics
            print(
                f"{entry.model_name}: "
                f"top5_2d={m.get('top5_2d', m.get('top5', 0.0)):.4f} "
                f"top5={m.get('top5', 0.0):.4f} "
                f"tanimoto={m.get('mean_best_of_5_tanimoto', 0.0):.3f}"
                + (
                    ""
                    if entry.confirmed
                    else f" (sample of {entry.test_spectra}; confirm with "
                         f"--confirm {entry.model_name})"
                )
            )
        else:
            print(
                f"{entry.model_name}: {entry.status}"
                + (f" ({entry.error})" if entry.error else "")
            )
        return 0

    entries = loop.run(on_run=push)
    scored = [e for e in entries if e.status == "scored"]
    print(f"\n{len(scored)} of {len(entries)} runs produced a score")
    for entry in scored:
        print(f"  {entry.model_name}: top5={entry.test_metrics.get('top5', 0):.4f} "
              f"tanimoto={entry.test_metrics.get('mean_best_of_5_tanimoto', 0):.3f}"
              + ("" if entry.confirmed
                 else f" (sample of {entry.test_spectra}; confirm with "
                      f"--confirm {entry.model_name})"))
    if loop.quota_stop is not None:
        print(quota_message(loop.quota_stop, loop.runs_left, args))
        return QUOTA_EXIT_CODE
    return 0


def quota_message(error, runs_left: int, args) -> str:
    """What to say when a batch stopped because the quota ran out.

    It says what was not done, when the quota is back as a clock time, and the
    command that asks for the rest, so nothing has to be worked out by hand.
    """
    if runs_left <= 0:
        return "\n".join([
            "",
            "Out of quota, so nothing was asked of the researcher. Nothing "
            "was recorded and this is not a harness fault.",
            f"The quota comes back at {error.when()}; the same command works "
            "again then.",
        ])
    rest = ["python scripts/run_agent.py", f"--runs {runs_left}"]
    if args.researcher != "auto":
        rest.append(f"--researcher {args.researcher}")
    if args.search_sample:
        rest.append(f"--search-sample {args.search_sample}")
    return "\n".join([
        "",
        f"Out of quota, so the batch stopped with {runs_left} of "
        f"{args.runs} runs not started. Nothing was recorded for them, no "
        "idea was used, and this is not a harness fault.",
        f"The quota comes back at {error.when()}. Ask for the rest then:",
        "  " + " ".join(rest),
    ])


if __name__ == "__main__":
    sys.exit(main())
