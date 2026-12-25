# Working in this repository

For a person: read `README.md`. This file is the short version for an agent
running the architecture search.

## What you may change

Anything under `src/nmr/models/`, plus new input or output representations
registered in `src/nmr/representations/`.

## The chemistry your candidates must satisfy

Every candidate is passed through `src/nmr/chem/sanity.py` before it is
ranked. A candidate that breaks a rule is deleted, so it costs you one of your
five places and nothing else: the right molecule, filtered out, scores zero.
`nmr.chem.sanity.is_sane(smiles, spectrum)` is the same check, so filter your
own beam with it rather than being filtered.

What is enforced: the molecular formula you were given exactly, no radicals,
the net charge the formula carries, no element the formula does not mention,
one molecule rather than two (a charged counter-ion is fine), no long chain of
identical heteroatoms, no triple bond or allene in a ring too small for it, no
double bond at the bridgehead of a small cage, protons when the spectrum shows
signals, and something that could produce a signal past 6.5 ppm.
`sanity.rules_text()` writes the live list into your prompt, so the rules you
are given are the rules you are judged by.

What is deliberately NOT enforced, and why it matters: the integration check.
Only 61% of the frozen test set's own true molecules pass it, because
NMRShiftDB2 reports one line per proton environment rather than one per
proton. `integration_consistent` is reported beside
`integration_consistent_ceiling` for that reason. 0.62 there is a perfect
score, not a bad one. `scripts/check_sanity_ceiling.py` measures every rule
against real molecules; the filter as a whole passes 99.93% of them.

## How a model is scored

`src/nmr/eval/evaluate.py`, scorer version 3. What ranks a model:

- `top5_2d` — the true molecule among your five, compared on 2D connectivity
  (the first InChIKey block, which is also what the splits are built on). 1D
  1H NMR in an achiral solvent cannot distinguish enantiomers, so this is the
  number the data can support. `top5` on the full InChIKey is reported beside
  it and is not the ranking.
- the tie-break is best-of-5 ECFP4 similarity on the spectra you answered,
  multiplied by `sane_candidate_rate` — the share of your candidates that
  survived the chemistry filter — and by the square root of your coverage.
  Similarity bought by returning impossible look-alikes is worth nothing.
- `sane_candidate_rate`, `filtered_candidates` and `filter_reasons` say how
  much of what you returned was impossible, and under which rule.
- `novel_candidate_rate`, `formula_match`, `valid_smiles`, `coverage` and
  `n_spectra` are shown on the leaderboard beside the accuracy, and every
  number is also reported split by dataset source and heavy-atom count
  (`Report.strata`).
- the scorer caps your answer at `top_k` and clips your probabilities itself,
  so returning five hundred candidates or a probability of 1.01 gains nothing.
  Calibration (`ece`, `brier`) is reported and is not part of the ranking.

Scorer v1 and v2 numbers are **not comparable** with these: v3 filters
candidates before ranking them, and v1 did not even cap the list at `top_k`.
`scorer_version` in the metrics says which scorer produced a row, and
`--no-sanity-filter` scores exactly as v2 did, for measuring what the filter
costs or gains a given model.

Only a run scored on the whole frozen test set reaches
`results/leaderboard.jsonl`. A run scored on a sample (`--search-sample`) or a
slice (`--test-limit`, `--limit`) stays in the notebook marked
`confirmed: false`, because the frozen file is ordered by source and its first
N rows are all NMRTrans.

## What you may not change

- `src/nmr/eval/evaluate.py` — the scorer.
- `src/nmr/chem/sanity.py` — the chemistry filter, and
  `scripts/check_sanity_ceiling.py`, the evidence that it is safe. Argue for a
  rule change in a harness run with measured numbers; do not patch it.
- `src/nmr/data/schema.py` — the data format.
- `splits/` and `data/processed/test_experimental.parquet` — the frozen test
  set. Never train on it, and never tune a hyperparameter against it. Use a
  slice of `train_experimental.parquet` as your validation set.
- `tests/` must keep passing (`pytest -q`).

## One experiment

1. Write a hypothesis in one sentence.
2. Add a model class that satisfies the contract in `src/nmr/models/base.py`,
   with its `input_representation` and `output_representation` set to the names
   it actually uses.
3. Tune on your own validation slice.
4. Score once: `python scripts/run_eval.py --model <name>`.
5. Commit the code and the result together. One commit, one experiment.

## The niche grid

Record every run under its niche: input representation x output representation
x model family. The point of the search is to keep the best model in each
niche, not only the best model overall, so a weak niche is worth exploring even
when a stronger niche exists.

## Hyperparameters

Declare what should be searched and the inner loop does it on
`data/processed/val_experimental.parquet`:

    SEARCH_SPACE = {"n_bins": ("int", 80, 800),
                    "temperature": ("log_float", 0.005, 0.5),
                    "use_integration": ("bool",),
                    "smoothing": ("categorical", [0, 1, 2, 4])}

## What your code may not do

Checked statically before it is imported (`src/nmr/agent/guardrails.py`):
no network, no subprocesses, no file writes, no calls to the builtins
`eval`, `exec`, `open`, `input` or `__import__`, no imports outside {numpy,
pandas, rdkit, selfies, torch, nmr, and a short list of standard-library
modules}, and no mention of the frozen test set anywhere in the source.
Exactly one class must carry `@register_model`.

Only a bare call counts, so `model.eval()`, `re.compile(...)`,
`torch.compile(...)`, `getattr` and `setattr` are all fine. The researcher's
prompt is generated from the same constants by `guardrails.rules_text()`, so
the rules it is given are always the rules it is judged by.

## Harness runs

`python scripts/run_agent.py --harness-run` asks you for a change to the
machinery rather than a model. You are shown the notebook's own faults, each
with an id (F1, F2, ...), and you reply with a unified diff plus a plain-
language explanation.

- Cite a fault by id. A change with no evidence behind it is rejected. The
  faults marked "asked for and not built yet" come from `ideas/harness-inbox.md`
  and are changes Adrien has asked for: they come first in the list, need no
  argument from the runs, and ask you to add something rather than fix
  something. A model run never sees that file.
- You may patch the files listed in `src/nmr/agent/protected.py` as `SURFACE`,
  and add files under `src/nmr/agent/` or `tests/`.
- You may not patch anything in `PROTECTED` there: the scorer, the checkers,
  the data format, the frozen test set and its manifest, the notebook and
  leaderboard records, or the review itself. The guardrail file is yours to
  fix, but the needles that keep generated code away from the frozen test set
  must stay, and no line you add anywhere may name it.
- Change one thing. The next harness run can make the next change.

Your patch is applied to a scratch copy, never to the live tree, and `pytest -q`
has to pass there. Then it waits for Adrien.

## The driver

`python scripts/run_forever.py` runs cycles until it is stopped: model runs,
a harness run every fifth cycle or after three failures in a row, and an idea
refill whenever your own queue of ideas drops below two. A refill asks you for
two or three new ideas in plain language and writes them into `ideas/inbox.md`
with `_From the researcher_` on the first line; Adrien's own ideas carry no
marker and are always taken first.

The driver, the status publisher and `scripts/run_forever.py` are `PROTECTED`:
a harness run may not rewrite the policy that decides when it is asked for a
patch, nor the only code that can write to the remote. After every run
the notebook, the leaderboard, the reports and the end of the console log are
pushed to the `research-status` branch. Nothing the driver does
applies a patch — that is still Adrien typing `git apply`.

## Current state

The reference models score 0% top-5 on the frozen test set, because they can
only return molecules they have already seen and no test molecule is in the
training data. `formula_markov_generator` in the seed bank is the first model
that can emit an unseen molecule; it is bad, but it is in the generative niche,
and beating it is the next milestone. See the end of `README.md` for what the
baselines do tell us.
