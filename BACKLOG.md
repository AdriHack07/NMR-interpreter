# Backlog

Everything agreed but not yet done, newest decisions first. Two kinds of item:

- **Idea** — plain language, already in `ideas/inbox.md`, so the research loop
  picks it up on its own. Nothing for a person to do.
- **Harness** — machinery that has to be built or a command someone has to run
  before the loop can try the thing.

Status as of 2026-12-25: 17 runs, 7 scored, best top-5 22.5% (2D) by
`j_bias_peak_transformer_elucidator`, on a 4,000-spectrum sample of the frozen
test set.

## Chemistry guardrails and the nonsense filter

| | |
|---|---|
| Kind | Harness |
| Status | In progress in the thread "Add chemistry sanity checks to predictions" |

Hard-coded chemistry rules that throw out impossible molecules before they are
scored, so a model never spends one of its five guesses on something no chemist
would accept. Being built elsewhere — do not start a second copy of it here.

## Model combinations, three ways

### 1. Pool the models' guesses and boost what several of them agree on

| | |
|---|---|
| Kind | Harness, blocked |
| Status | Blocked on saved predictions (below) |

Four models now score above zero on different representations. If three of them
independently put the same molecule in their five, that molecule is probably
right. **Checked 2026-12-25: this cannot be done yet.** `nmr.eval.evaluate`
counts hits as it goes and keeps only the totals; no per-spectrum prediction is
written anywhere. Prerequisite:

- **Save each model's top five per spectrum** (`Harness`, not started). An
  optional predictions file written beside the report, one line per spectrum
  with the five SMILES and their probabilities. It must not change any metric.
  Then each of the four scoring models is re-run once with it on
  (~40–65 min each on the 4,000 sample) and the pooling can be built and tested
  offline, with no model re-training at all.

### 2. Swap parts between models, and one shared spectrum simulator as judge

| | |
|---|---|
| Kind | Harness |
| Status | Not started; the model-level trial is queued as an idea |

The long version is a reranking module any model can call: predict the spectrum
back from a candidate structure and keep the candidates whose predicted
spectrum matches what was measured. Before building that as shared machinery,
the loop will try it inside a single model ("check a guess by predicting its
spectrum back", in the inbox).

### 3. A run type that cross-breeds the top two models

| | |
|---|---|
| Kind | Harness |
| Status | Not started |

A third run type beside a model run and a harness run: hand the researcher the
code and scores of the two best models and ask for one model that keeps what
worked in both. For now the same thing is queued as an ordinary idea, which
costs nothing to try.

## New ideas, all queued in the inbox

| Idea | Why |
|---|---|
| Train on roughed-up copies of clean spectra | The best model gets 19.5% on NMRTrans but 13.0% on NMRShiftDB2. Real spectra are messier than the training ones. |
| Work out how many hydrogens each peak stands for, first | Integration is the strongest single clue and the models reach for it last. |
| Guess the skeleton first, then the details | 22.5% of answers are right if stereochemistry is ignored, against 16.6% if it is not. |
| Check a guess by predicting its spectrum back | The only way to tell two stereoisomers apart from one spectrum. |
| Combine what the two best models do | Different representations, similar scores: they are probably right about different molecules. |
| Say how sure it is, per guess | Five guesses are only useful to a chemist with trustworthy probabilities on them. |
| Learn from its own confident answers | Plenty of unlabelled real spectra exist; the frozen test set stays untouched. |

## Other harness work

| Item | Status |
|---|---|
| Confirm the four sample-scored models on all 38,918 spectra (`--confirm MODEL`, ~31 min each) | Not started |
| Leftovers from Gemini's harness review: `raw_vector` dead code, `peak_set` truncating `j_values[:2]`, the 14 ppm clip, no timeout around `fit`/`evaluate`, no file locking on `notebook.jsonl`, NMRBank and the simulated set never loaded | Not started |
| Move the repo out of `~/Documents` on the Mac, where cloud offloading keeps breaking git | Offered, not agreed |
