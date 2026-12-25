# Backlog

Everything agreed but not yet done, newest decisions first. Three kinds of
item:

- **Idea** — plain language, in `ideas/inbox.md`, picked up by a model run.
- **Harness ask** — a change to the machinery, in `ideas/harness-inbox.md`,
  picked up by a harness run (`--harness-run`). A model run never sees that
  file, so an ask can't be mistaken for a model to build.
- **Person** — something only Adrien can do or decide.

Everything below is now queued for Gemini except the last table.

Status as of 2026-12-25: 17 runs, 7 scored, best top-5 22.5% (2D) by
`j_bias_peak_transformer_elucidator`, on a 4,000-spectrum sample of the frozen
test set.

## Chemistry guardrails and the nonsense filter

| | |
|---|---|
| Kind | Harness |
| Status | **Done**, merged 2026-12-25 as PR 8 |

`src/nmr/chem/sanity.py`: hard chemistry rules that delete impossible
candidates before they are ranked, so a model never spends one of its five
places on something no chemist would accept. 99.93% of real molecules pass it.
It is `PROTECTED`, and `sanity.rules_text()` writes the live rules into the
researcher's prompt. Scorer v3 numbers are not comparable with v2.

## Model combinations, three ways

### 1. Pool the models' guesses and boost what several of them agree on

| | |
|---|---|
| Kind | Harness ask |
| Status | Queued in `ideas/harness-inbox.md`, second — it says plainly not to start before the guesses are saved |

Four models now score above zero on different representations. If three of them
independently put the same molecule in their five, that molecule is probably
right. **Checked 2026-12-25, still true of scorer v3: this cannot be done yet.**
`nmr.eval.evaluate` counts hits as it goes and keeps only the totals; no
per-spectrum prediction is written anywhere. So the first harness ask is:

- **Save each model's five guesses, one line per spectrum** — queued first in
  `ideas/harness-inbox.md`. The scorer is `PROTECTED`, so the ask tells the
  researcher to do it in the loop instead, which may run the model itself.
  Re-running the model over the scored spectra costs a few minutes against a
  run of several hours and leaves every leaderboard number untouched.

Meanwhile the version that *can* be built as a single model today — one model
that reads the spectrum two or three ways at once and pools its own lists — is
queued as an ordinary idea.

### 2. Swap parts between models, and one shared spectrum simulator as judge

| | |
|---|---|
| Kind | Idea |
| Status | Queued: "Grow a spectrum simulator the whole project can use as a judge" |

The long version is a reranking module any model can call: predict the spectrum
back from a candidate structure and keep the candidates whose predicted
spectrum matches what was measured. The idea is written so the researcher
builds the simulator inside a model first but as a part in its own right — a
thing that takes a molecule and returns a spectrum — so it can be lifted out
afterwards and handed to every other model.

### 3. A run type that cross-breeds the top two models

| | |
|---|---|
| Kind | Harness ask |
| Status | Queued in `ideas/harness-inbox.md`, third |

A third run type beside a model run and a harness run: hand the researcher the
code and scores of the two best models and ask for one model that keeps what
worked in both. The one-off version of the same thing is also queued as an
ordinary idea, which costs nothing to try before the run type exists.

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
| One model that reads the spectrum several ways at once and pools the answers | The buildable half of pooling, while the guesses are not saved yet. |
| Grow a spectrum simulator the project can use as a judge | Meant to be lifted out of the model and shared. |
| Make it worth something to keep quiet rather than guess wrong | A confident wrong answer costs a chemist an afternoon; "I don't know" does not. |

## Reward a model for not saying the wrong thing

| | |
|---|---|
| Kind | Harness ask + idea |
| Status | Queued in both, 2026-12-25 |

Adrien's words: "we should reward a bit more the model for not saying the wrong
thing." Today abstaining is worth nothing — `coverage` is reported and the
tie-break is multiplied by its square root, so a skipped spectrum is a plain
miss and an honest "I don't know" costs exactly what a confident wrong answer
costs.

The ranking half is a harness ask, because it changes
`tuning.objective_value`. That file is `SURFACE`, so Gemini may patch it, and
`Entry.score` uses the same function so the leaderboard and the inner tuning
loop cannot drift apart. The reward has to stay **small**: `top5_2d` must still
decide the ranking, or a model wins by answering less. The ask requires the
explanation to say what stops a model that abstains on everything.

The number it needs — right-rate among confident answers, beside the share
answered — cannot come from the scorer, which is `PROTECTED` and reports only
`ece`, `brier` and `coverage`. The ask says to compute it in the loop from the
saved guesses, which is why it sits after the saved-guesses ask.

Two things to expect: the patch waits for Adrien to apply it, and once
`objective_value` changes, scores recorded before are no longer comparable with
scores after, just as a scorer version bump would be.

## Only Adrien can do these

| Item | Status |
|---|---|
| Confirm the four sample-scored models on all 38,918 spectra (`--confirm MODEL`, ~31 min each) | Not started |
| Leftovers from Gemini's harness review: `raw_vector` dead code, `peak_set` truncating `j_values[:2]`, the 14 ppm clip, no timeout around `fit`/`evaluate`, no file locking on `notebook.jsonl`, NMRBank and the simulated set never loaded | Not started |
| Move the repo out of `~/Documents` on the Mac, where cloud offloading keeps breaking git | Offered, not agreed |
