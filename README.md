# NMR interpreter

Give it a 1H NMR spectrum and the molecular formula; get back the five most
likely molecules, each with a probability.

This repository is the **harness**: the data, the frozen test set, the fixed
scorer, and the contract a model has to satisfy. Models come and go; the
harness does not change, so every result stays comparable.

```
src/nmr/
  agent/                 the research loop
    researcher.py        Gemini (API key), Antigravity CLI (AI Pro), fallback
    loop.py              one experiment, start to finish, unattended
    notebook.py          the lab notebook, leaderboard and niche grid
    inbox.py             your ideas, and the reports written back to you
    guardrails.py        what generated code is not allowed to do
    tuning.py            the inner hyperparameter loop
  data/schema.py         the one data format: Peak, Spectrum, Record
  data/sources.py        readers that turn each raw dataset into Records
  representations/
    inputs.py            ways to show a spectrum to a model   (swappable)
    outputs.py           ways to write a molecule for a model (swappable)
  chem/checkers.py       RDKit validity, formula match, proton count, Tanimoto
  chem/sanity.py         the hard chemistry rules a candidate must satisfy
  models/base.py         the model contract
  models/baselines.py    the two reference models
  eval/evaluate.py       the fixed scorer — the only thing that grades a model
scripts/
  download_data.py       fetch the raw datasets
  build_datasets.py      convert them and freeze the test set
  check_sanity_ceiling.py  measure the chemistry rules on real molecules
  run_eval.py            train a model and score it
  run_agent.py           run the research loop
ideas/inbox.md           where you write ideas, in plain language
ideas/reports/           what came back, in plain language
splits/                  the manifest that pins the frozen test set
tests/                   tests for the harness and the loop
```

## Getting started

```bash
pip install -e ".[dev]"
python scripts/download_data.py          # ~80 MB, the experimental data
python scripts/build_datasets.py         # ~2 minutes
pytest -q
python scripts/run_eval.py --model peak_retrieval
```

`scripts/download_data.py --include ibm` also fetches the 10.4 GB IBM
simulated archive. Unzip its parquet shards into `data/raw/ibm/` and
`build_datasets.py` will pick them up as `train_simulated.parquet`.

## The data

| File | Spectra | What it is |
| --- | --- | --- |
| `data/processed/test_experimental.parquet` | 38,918 | **Frozen test set.** NMRTrans test split (21,298, peak lists read out of papers) plus the 1H spectra of NMRShiftDB2 (17,620, measured and assigned). |
| `data/processed/train_experimental.parquet` | 185,438 | NMRTrans train + validation, minus the tuning split. |
| `data/processed/val_experimental.parquet` | 4,070 | Held out of training for hyperparameter tuning, so the frozen test set is never tuned against. |
| `data/processed/train_nmrbank.parquet` | 90,826 | NMRBank, confidence > 0.8, for experimental fine-tuning. |
| `data/processed/train_simulated.parquet` | — | IBM multimodal simulated 1H (only the 100-molecule sample until the full archive is downloaded). |

**The rule the project depends on:** no molecule in the frozen test set appears
in any training file. Matching is by the first block of the InChIKey, so a
stereoisomer or salt form of a test molecule is removed from training too.
`splits/test_experimental.json` records the file hashes and
`splits/test_skeletons.txt` lists the 37,983 banned structures.

## The model contract

A model is one class:

```python
from nmr.models.base import BaseModel, Candidate, normalise

class MyModel(BaseModel):
    name = "my_model"
    input_representation = "peak_set"      # a key of INPUT_REPRESENTATIONS
    output_representation = "selfies"      # a key of OUTPUT_REPRESENTATIONS

    def fit(self, records):                # records: Iterable[Record]
        ...
        return self

    def predict(self, spectrum, top_k=5):  # spectrum: Spectrum
        return normalise([Candidate("CCO", 0.4), ...], top_k)
```

Everything inside is free: representation, architecture, search, chemistry
tricks. The only things fixed are what goes in (`Spectrum`: peaks, molecular
formula, solvent, field) and what comes out (up to five SMILES with
probabilities that sum to at most 1).

Register it in `MODELS` in `src/nmr/models/baselines.py` — or in your own
module — and `scripts/run_eval.py --model my_model` scores it.

## Chemistry sanity: what a prediction is not allowed to be

Two layers, both hard-coded, both generated from the same rule table in
`src/nmr/chem/sanity.py`.

Up front, the researcher's prompt states the rules, so a model is never
designed to produce something that will be thrown away. After prediction, the
scorer deletes every candidate that breaks one, before anything is ranked: a
nonsense answer costs one of the five places rather than occupying it. Each
run reports `sane_candidate_rate`, `filtered_candidates` and `filter_reasons`,
so a model that leans on impossible structures is visible, and the plain
report written for Adrien says in words what was deleted and why.

The rules: the exact molecular formula given with the spectrum, no radicals,
the charge the formula carries, no element the formula does not mention, one
molecule rather than two (a charged counter-ion is allowed), no long chain of
identical heteroatoms, no triple bond or allene in a ring too small for it, no
double bond at the bridgehead of a small cage (Bredt's rule), protons when the
spectrum reports signals, and something that could produce a signal past
6.5 ppm.

A filter that removes true answers costs accuracy directly, so every rule is
measured against the frozen test set's own true molecules:

    python scripts/check_sanity_ceiling.py

**99.93%** of the 38,918 real molecules pass the whole filter (the 0.07% that
do not are organometallics and odd-valence records whose SMILES RDKit reads as
radicals). Five rules measured at exactly 1.0000. Two were measured and left
switched off, because real molecules break them:

- `integration_mismatch` — the true molecule passes it only **61%** of the
  time (21.6% on the NMRShiftDB2 half, which reports one line per proton
  environment rather than one per proton). This is why the 22 December models
  all sit near `integration_consistent` 0.62: that is the ceiling, not a
  fault. The scorer now reports `integration_consistent_ceiling` beside it.
- `too_few_environments` — 89.7%; real peak lists split multiplets into
  several lines.

`--no-sanity-filter` on `run_eval.py` and `run_agent.py` turns the filter off
and scores exactly as scorer v2 did, so its effect on any model can be
measured both ways.

## What the scorer measures

`top1`, `top3`, `top5` accuracy, plus:

- `valid_smiles` — can RDKit read the candidates
- `formula_match` — do they have the given molecular formula
- `sane_candidate_rate` — what share survived the chemistry filter, with
  `filter_reasons` naming the rule that deleted the rest
- `integration_consistent` — do their proton counts fit the reported integrals,
  read against `integration_consistent_ceiling`
- `mean_top1_tanimoto`, `mean_best_of_5_tanimoto` — how close a wrong answer
  came (ECFP4), so partial credit is visible
- `ece` — calibration: are the probabilities honest
- `coverage` — how often the model answered at all

Results land in `results/<model>-<timestamp>.json` and one line per run in
`results/leaderboard.jsonl`.

## Where the baselines stand

Trained on `train_experimental.parquet` (185,438 spectra), scored on the full
frozen test set:

| Model | top-1 | top-5 | formula match | best-of-5 Tanimoto | coverage |
| --- | --- | --- | --- | --- | --- |
| `formula_prior` (ignores the spectrum) | 0.000 | 0.000 | 0.65 | 0.24 | 1.00 |
| `peak_retrieval` (nearest neighbour) | 0.000 | 0.000 | 1.00 | 0.23 | 0.69 |

Both score zero, and that is the point. Neither model can invent a structure:
they can only return molecules they saw in training, and every test molecule
was removed from training on purpose. **Zero is the floor. The first model that
scores above it will have to build a molecule, not look one up.**

The pipeline itself is sound: give the retrieval model spectra whose molecules
*are* in its bank and it scores 99.97% top-1 (`run_eval.py --model
peak_retrieval --test data/processed/train_experimental.parquet --limit 3000`).
So a zero on the frozen test is a statement about the model, not about the
plumbing.

What the baselines do tell us:

- Peak lists alone place a molecule only loosely — nearest-neighbour retrieval
  on binned shifts lands at 0.23 Tanimoto, barely past the 0.24 a
  spectrum-blind formula prior gets. The signal is in which protons couple to
  which, not in the shifts alone.
- The molecular formula is a strong constraint: filtering candidates by formula
  takes `formula_match` from 0.65 to 1.00 for free.
- `peak_retrieval` answers only 69% of the test spectra, because a third of the
  test formulas never occur in the training set. Any retrieval-style component
  needs a fallback.

## The research loop

The point of the project is not one model but a loop that keeps trying models.
`scripts/run_agent.py` runs it: a researcher proposes one experiment, writes
the model, the harness scores it, and the notebook remembers what happened.

```bash
python scripts/run_agent.py --runs 5            # whichever researcher is available
python scripts/run_agent.py --status            # leaderboard, niches, your waiting ideas
```

### Who the researcher is

| `--researcher` | What it uses | Notes |
| --- | --- | --- |
| `antigravity` | The Antigravity CLI (`agy`), signed in with a Google account | This is how a **Google AI Pro** subscription pays for the loop and unlocks Neon. Sign in once with `agy login --no-browser`; after that `agy -p` needs no browser. Quota is a five-hour window with a weekly cap, and the CLI exits with code 3 when it runs out — the loop logs that and moves on. It has to run on the machine that holds the sign-in. |
| `gemini` | `GEMINI_API_KEY` against the Gemini REST API | A free key works ([AI Studio](https://aistudio.google.com/apikey)); AI Pro also grants $10/month of Google Cloud credit you can point at a paid key to reach the larger models. Runs anywhere, including an unattended container. |
| `scripted` | A bank of hand-written models in `src/nmr/agent/seed_models/` | No key, no network. For developing the loop, and so an unattended run has something to do when quota is gone. It cannot read your ideas, so it leaves them in the inbox for a real researcher. |
| `auto` (default) | Antigravity if signed in, else an API key, else the seed bank | |

### What one run does

1. Takes the oldest unchecked idea from `ideas/inbox.md`. Your ideas come
   first, always.
2. Asks the researcher for a hypothesis and a complete Python module.
3. Checks the code before importing any of it: no network, no subprocesses, no
   file writes, no imports outside a small list, and nothing that so much as
   mentions the frozen test set. A rejected proposal costs one run; an
   accepted bad one would cost the whole leaderboard.
4. Writes it to `src/nmr/models/experiments/` and imports it.
5. Tunes its `SEARCH_SPACE` on `val_experimental.parquet` (Optuna if it is
   installed, random search if not).
6. Scores it **once** on the frozen test set.
7. Writes the notebook entry, the leaderboard line, and — for one of your
   ideas — a plain-language report in `ideas/reports/`, then ticks the box in
   your inbox with a one-line outcome.

A run that fails is written down too, with the error, so the next proposal can
see what went wrong.

### The niche grid

Every run is filed under its niche: input representation x output
representation x model family. The loop keeps the best model in each niche
rather than only the best overall, and every fifth run is told to aim at an
empty or weak niche. That is what stops the search from grinding on one idea.

### The idea inbox

```markdown
## [ ] Tell the model which protons are neighbours, not just where they are

The J values say which hydrogens couple to each other, which is really a graph
of who is next to whom. Try giving the model the graph itself.
```

That is the whole format. No need to say how to build it.

### Harness runs: the researcher fixing its own machinery

Every fault of the first real session — a guardrail that read `model.eval()` as
an attack, a 600 s timeout, a prompt that grew with every failure, an idea
ticked off by a run that never scored — was in `results/notebook.jsonl` before
anyone read it. A harness run shows the researcher that evidence and asks for a
change to the machinery instead of another model:

```bash
python scripts/run_agent.py --harness-status   # the faults, as the researcher sees them
python scripts/run_agent.py --harness-run      # ask for one change
```

It may propose changes to its own prompt, the guardrail list, what the notebook
records, the niche axes, the objective, the tuning budget, the loop itself. It
may not touch the scorer, the chemistry checkers, the data format, the frozen
test set or its manifest, the notebook and leaderboard records, or the review
that enforces this — a patch naming one of those is rejected unread and the
rejection is logged. Every proposal has to cite a fault from the digest by id,
apply cleanly to a scratch copy, leave the anti-peeking needles in the guardrail
intact, and keep `pytest -q` green in that copy.

**Nothing self-applies.** A harness run writes `patch.diff`, an
`explanation.md` written for a chemist, and `review.json` under
`harness/proposals/<id>/`, and stops. Applying is you typing `git apply`. See
`harness/README.md`.

A harness change has no score of its own, so it is judged on the runs that
follow it: `--harness-applied <id>` records where in the notebook it landed, and
`--harness-effect <id>` compares the runs since with the runs before — share of
runs reaching a score, share rejected, share broken, niches filled, best score,
median run seconds. Three runs each side at the very least, and even then it is
a signal rather than a result.

## Running it unattended

```bash
source .venv/bin/activate
caffeinate -i python scripts/run_forever.py
```

That is the whole command. The driver keeps going until you stop it, and the
researcher is never left idle waiting for anyone.

One cycle is one of three things:

- a **model run**, exactly as above: idea, hypothesis, code, guardrails,
  tuning, one score, notebook entry;
- a **harness run** every fifth cycle (`--harness-every`), or sooner when three
  runs in a row have failed (`--harness-after-failures`), because a streak of
  failures is usually the machinery rather than the ideas. It writes a patch and
  applies nothing;
- an **idea refill**: once the researcher's own queue drops below two ideas, it
  is shown the notebook and asked for two or three more, which go into
  `ideas/inbox.md` under a marker of their own. Your ideas are still taken
  first, always, however old they are. This is what makes the loop self-feeding:
  nobody has to write the next idea.

What it survives: a model that crashes, code that is rejected, an answer that is
not JSON, `agy` timing out, and quota running out — that one is a wait that
doubles up to `--max-quota-wait`, not an end. Ctrl-C finishes the step in
flight, saves its state and exits; starting it again carries on from there. The
notebook and the leaderboard are only ever appended to, and one repository can
hold only one driver at a time (`results/driver.lock`).

### How it reports back

Nothing on the machine running the loop can start a session in the project, so
the driver does not try to tell anyone anything. It leaves a report instead:
after every cycle it pushes the results to the `research-status` branch.
`scripts/run_agent.py` does the same after every run, so a long `--runs N`
session is visible while it is still going (`--no-publish` turns it off; the
`scripted` researcher only publishes with `--publish`).

| On the branch | What it is |
| --- | --- |
| `status.md`, `status.json` | the summary, for a person and for a program |
| `results/notebook.jsonl` | every run, with its scores or its error |
| `results/leaderboard.jsonl` | runs scored on the whole frozen test set |
| `ideas/reports/*.md` | the plain-language reports |
| `console-tail.txt` | the last 300 lines the loop printed |

```bash
git fetch origin research-status && git show origin/research-status:status.md
python scripts/run_forever.py --status-only        # push what is on disk now
python scripts/run_forever.py --status-only --no-publish   # just print it
```

The report says how many runs there have been, how many reached a score, the
best model, which niches are filled, how many ideas are waiting, which harness
changes passed review and are waiting for you, and what the driver last
survived.

The commit is built with git plumbing from a fixed list of files, on a
throwaway index, so no model file and no harness patch can reach the remote
even by accident — and the index of your own working tree is never touched.
`src/nmr/agent/driver.py`, `src/nmr/agent/status.py` and
`scripts/run_forever.py` are in `PROTECTED`, so a harness run cannot rewrite
the policy or the publisher either.

Home directories, email addresses and anything shaped like a key or a token are
replaced in the published copies, because this repository can be read by anyone.
The files on your disk stay as they are.

### Useful flags

| Flag | Default | What it does |
| --- | --- | --- |
| `--cycles N` | never stop | stop after N cycles; good for a first test |
| `--search-sample N` | 4000 | score each run on a fixed sample instead of all 38,918, which takes half an hour a run |
| `--harness-every N` | 5 | how often the researcher is asked to fix the machinery; 0 turns it off |
| `--refill-count N` | 3 | how many ideas one refill may add; 0 turns the refill off |
| `--quota-wait S` | 900 | first wait when quota runs out; it doubles up to `--max-quota-wait` |
| `--no-publish` | off | write the status file but do not touch the remote |

## Design notes

- Downloaded files are untrusted. `data/sources.py` inspects a pickle's opcodes
  and refuses to load one that could run code.
- NMRShiftDB2 stores one shift per assigned proton; protons on the same atom
  are collapsed into one peak with an integration.
- Experimental peak lists routinely omit OH and NH protons, so
  `integration_consistent` lets a candidate have more protons than were
  reported — but only as many more as it has exchangeable ones (on N, O or S),
  plus one for overlapping multiplets. It is bounded both ways: before scorer
  v2, C50H102 passed on nearly every spectrum in the set. It is measured and
  never filtered on: see the sanity section above for the 61% ceiling.
- Scoring reports 2D connectivity accuracy (`top5_2d`, the first InChIKey
  block) beside the strict full-InChIKey accuracy. A 1D proton spectrum in an
  achiral solvent cannot distinguish enantiomers, and the splits are built on
  the 2D key, so marking the right connectivity wrong for the wrong
  stereocentre was scoring something the experiment cannot see.
- Every number is also reported by dataset source and by heavy-atom count.
  Half the frozen test set is NMRShiftDB2, which carries no J-values and no
  multiplicities, and the molecules run from ten heavy atoms to over thirty; a
  single pooled average over 38,918 such spectra says very little.

## PeakFormer: the first hand-built model

`src/nmr/models/library/` is where models written by hand live, beside the
gitignored `experiments/` the agent loop writes into. The first of them is
`peakformer_formula_decoder`: a transformer that reads the peak list as a set
of tokens and writes the structure out one atom at a time, inside a hard
formula constraint.

What is new about it, against the elucidators on the leaderboard:

- **The formula is enforced during decoding, not checked afterwards.** Every
  beam carries an atom budget. A token that would spend a heavy atom the
  formula does not have left is masked out, the end-of-sequence token is
  masked until the budget is exactly spent and every ring and branch is
  closed, and a branch cannot be opened when fewer than two atoms remain. So
  `formula_match` is 1.00 by construction and no beam slot is ever spent on a
  molecule the scorer would delete.
- **It is trained on deliberately damaged spectra.** `features.degrade` throws
  away integration, multiplicity and coupling constants at random and merges
  lines by environment, because that is what NMRShiftDB2 — the measured half
  of the frozen test set — actually reports.
- **The beam is re-ranked on chemistry the decoder cannot see:** how many
  protons the candidate would put above 6.5 ppm and between 4.5 and 6.5,
  against the integration that was measured.

Trained for 150 minutes on four CPU cores (4.5 passes over the 185,438
training spectra, validation cross-entropy 1.18 -> 0.43), scored with
`scripts/score_sample.py` on the same seeded 4,000-spectrum sample the agent
loop uses, under scorer v3:

| | top-5 (2D) | top-1 (2D) | similarity | coverage |
| --- | --- | --- | --- | --- |
| all 4,000 | 10.1% | 4.9% | 0.33 | 0.94 |
| <= 10 heavy atoms (n=359) | **38.7%** | 22.6% | 0.53 | |
| 11-15 (n=748) | 19.4% | 8.6% | 0.40 | |
| 16-20 (n=911) | 9.8% | 4.4% | 0.36 | |
| > 20 (n=1,982) | 1.6% | 0.6% | 0.25 | |
| NMRShiftDB2, measured (n=1,811) | **10.8%** | 5.6% | 0.27 | |
| NMRTrans, simulated (n=2,189) | 9.6% | 4.3% | 0.37 | |

Two things in that table matter more than the headline.

The **measured/simulated gap is gone**: 10.8% on the real spectra against 9.6%
on the simulated ones. Every model on the leaderboard before this one is 20 to
28 points better on the simulated half than on the measured half, because it
leans on integration and J-values that the measured half does not carry. This
one is trained not to, and the asymmetry disappears — on the half of the data
that corresponds to what a chemist actually hands you.

And the remaining loss is **entirely a size problem**. Below ten heavy atoms
the model is already competitive; above twenty, where half the test set sits,
it is near zero, because writing thirty atoms in a row compounds every error
and 4.5M parameters trained for two and a half CPU-hours is nowhere near
enough for that. This model is compute-starved, not mis-designed: it should be
retrained on a GPU (`--device` on an Apple-silicon Mac, or any rented card)
before anything else is concluded about it.

### The check that found the bug in it

The first training run of this model reached a respectable loss and scored
zero. The reason was an inverted attention mask: in torch a boolean
`attn_mask` means "True = take part in attention", and passing the padding
mask negated masks out every real token. Nothing fails loudly — the decoder
still learns to write valid molecules from the formula alone, and the loss
falls on schedule.

What exposed it was one measurement, and it is worth running against any model
in this repository: score the model's cross-entropy on its own spectrum, then
on a stranger's peak list with the same formula, then on no peaks at all. All
three came back at 0.8023. A model whose loss does not move when you take its
input away is not using it. `test_decoder_reads_the_spectrum` is the
unit-test-sized version of the same check.
