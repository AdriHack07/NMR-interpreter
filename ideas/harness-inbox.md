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

## [ ] Make a run refuse to score with the wrong scorer, and say which one it used

Every one of the 14 scored runs in the notebook, the newest included, reports
`scorer_version: 2`. The chemistry sanity filter that was added as scorer
version 3 has therefore never once been active: no run reports
`sane_candidate_rate`, `filtered_candidates` or `filter_reasons`, and none of
the numbers on the leaderboard were produced with impossible molecules removed.
The cause is mundane — the machine running the loop was on older code than the
scorer — but nothing in the harness noticed or said so, and it cost a whole
night of runs whose numbers cannot be compared with anything scored later.

Build the check:

- a run states the scorer version it is about to use before it starts tuning,
  in the console line and in the status file, not only afterwards in the
  notebook;
- a run whose scorer version is lower than the one the checked-out code
  declares (`SCORER_VERSION` in `src/nmr/eval/evaluate.py`) stops with a plain
  message saying the working copy is stale, instead of spending hours producing
  a number that cannot be compared;
- the leaderboard refuses to rank two entries scored by different versions
  against each other, rather than mixing them silently.

`src/nmr/eval/` is PROTECTED, so do not patch the scorer: read
`SCORER_VERSION` from it and do the work in the loop and the notebook. Say in
the explanation what the check does when the versions match, so the normal path
is not made slower or louder.

## [ ] Work out why 10 of the 24 runs produced nothing, and salvage the one fault that is left

Ten runs in the notebook never scored: two rejected, eight broken. Read them
yourself and confirm or correct this reading before proposing anything —

- the two rejected (`j_coupling_gnn`, `deepsets_fingerprint_ranker`, both 22
  December) were killed by the old guardrail, which banned any call *named*
  `compile` or `getattr`, so `torch.compile()` and ordinary attribute lookups
  looked like attacks. That rule was narrowed the same evening;
- seven of the eight broken runs are from a 61-minute window on 22 December and
  all say the same thing: the researcher command did not finish. That was the
  600-second researcher timeout, now 2400;
- one broken run is not extinct: `no_proposal_20261222-204058` says "agy did
  not answer within 2400s". Runs since then take 3,200–8,500 seconds each, so a
  silent 40-minute researcher stall is the one failure mode still live, and it
  currently burns 40 minutes and leaves nothing at all behind.

What to build is the last one: a researcher call that stalls should not cost
the whole run. Options worth weighing in the explanation — streaming the
researcher's output so a stall is visible while it happens rather than at the
timeout; retrying once with a shorter, smaller prompt before giving up;
keeping whatever partial answer came back so the notebook records something
usable instead of `no_proposal_`. Pick one and say why the other two are worse.

Second, smaller: nine of those ten failures were faults the harness could have
caught before spending the time. Say in the proposal whether a cheap check
exists that would have caught them — for instance running the guardrail against
the researcher's answer before anything is imported or tuned, and reporting the
exact rule and line back to the researcher for one retry, instead of throwing
the whole proposal away.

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
