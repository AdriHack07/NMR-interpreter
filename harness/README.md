# Harness proposals

A harness run asks the researcher to fix the machinery instead of proposing a
model:

    python scripts/run_agent.py --harness-status   # what the notebook says is wrong
    python scripts/run_agent.py --harness-run      # ask for a change

Each run leaves a directory here:

    <id>/patch.diff        the change, as a unified diff
    <id>/explanation.md    read this one: what is wrong, what it changes, why
    <id>/review.json       every check the patch passed, and whether you applied it

**Nothing here has been applied.** A proposal becomes real only when you type

    git apply harness/proposals/<id>/patch.diff
    python -m pytest -q
    python scripts/run_agent.py --harness-applied <id>

The last line starts the clock, so that after a few more model runs

    python scripts/run_agent.py --harness-effect <id>

can compare the runs since the change with the runs before it. That comparison
is the only score a harness change has: a model is judged by top-5, a change to
the machinery by whether more runs reach a score, fewer are rejected, fewer
break, and more niches fill.

Rejected proposals are kept here too, with the reason in `explanation.md` and
in `results/harness_log.jsonl`. A researcher that keeps trying to edit the
scorer is worth noticing.
