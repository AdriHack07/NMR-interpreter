# Harness inbox

Changes to the *machinery* that Adrien wants built. These are not model ideas:
nothing here is something a single model can be. They are read only by a
harness run —

    python scripts/run_agent.py --harness-run

— which shows them to the researcher first, ahead of anything the notebook
shows, as faults it may cite. A model run never sees this file, so an item here
can never be mistaken for an idea to build a model out of.

A harness run writes a patch and an explanation under `harness/proposals/`; it
never applies itself. Tick the box here once the change is actually applied
(`python scripts/run_agent.py --harness-applied <id>`), otherwise the next
harness run will propose it again.

One per `##` heading, same as `ideas/inbox.md`.

---

## [ ] Save each model's five guesses, one line per spectrum

Right now a scored run leaves behind its totals and nothing else: how often it
was right, how similar its wrong answers were. The five molecules it actually
guessed for each spectrum are thrown away the moment they are counted. That
makes it impossible to compare two models answer by answer, or to combine them.

After a model has been scored, write its guesses to a file beside the run's
report — one line per spectrum, with the spectrum's id, the five SMILES and the
probability on each.

The scorer is off limits to you, so do not try to patch it: do this in the
loop, which is allowed to run the model itself. Running the model a second time
over the scored spectra costs a few minutes next to a run of several hours, and
it keeps the numbers on the leaderboard untouched, which matters more.

## [ ] Pool the saved guesses of several models and boost what they agree on

Once the guesses are saved, four models that each get 13–22% of the answers
right can be read together. If three of them independently put the same
molecule in their five, that molecule is far more likely to be the right one
than its position in any one list suggests.

Build the step that does this: read the saved guesses of several models, score
each molecule by how many models proposed it and how highly, and produce one
pooled list of five. It needs no training and no GPU — it is arithmetic over
files that already exist.

**Do not start this before the guesses are being saved.** If that is not built
yet, build that instead.

## [ ] A run type that cross-breeds the two best models

Beside a model run and a harness run, add a third kind: hand the researcher the
code and the scores of the two best models in the notebook and ask for one
model that keeps what worked in both. The two best right now read the spectrum
in completely different ways and score about the same, which usually means they
are right about different molecules.

## [ ] Reward a model a bit more for not saying the wrong thing

Adrien's ask: abstaining should be worth something. Today it is worth nothing.
`coverage` is reported and the ranking in `tuning.objective_value` multiplies
the tie-break by its square root, so skipping a spectrum is simply a miss, and
a confident wrong answer and an honest "I don't know" cost exactly the same.

Two halves, and only the first is yours to patch:

**The ranking.** `objective_value` in `src/nmr/agent/tuning.py` is `SURFACE`,
so you may change it. `Entry.score` uses the same function, so the leaderboard
and the inner tuning loop stay in step by themselves. Add a small reward for a
model whose confident answers are right more often than its unconfident ones.
**Keep it small** — `top5_2d` must stay the thing that decides the ranking, and
the reward must be small enough that a model cannot climb by answering less.
Say in your explanation what stops a model that abstains on everything from
winning; a proposal that does not answer that is not finished.

**The number it needs.** Accuracy among confident answers (the right-rate above,
say, 90% confidence) next to the share of spectra answered. The scorer is
`PROTECTED` and reports only `ece`, `brier` and `coverage`, which is not enough:
do not try to patch the scorer. Compute it in the loop from the saved guesses
instead, which is why this ask comes after "Save each model's five guesses".

Two honest warnings. First, nothing here applies itself: your patch lands under
`harness/proposals/` and waits for Adrien. Second, changing `objective_value`
changes what the leaderboard means, so every score recorded before it is no
longer comparable with every score after it, exactly as a scorer version bump
would be. Say so in your explanation.
