# Working in this repository

For a person: read `README.md`. This file is the short version for an agent
running the architecture search.

## What you may change

Anything under `src/nmr/models/`, plus new input or output representations
registered in `src/nmr/representations/`.

## What you may not change

- `src/nmr/eval/evaluate.py` — the scorer.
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

## Current state

The two reference models both score 0% top-5 on the frozen test set, because
they can only return molecules they have already seen and no test molecule is
in the training data. The first model that generates structures will beat them
by definition. See the end of `README.md` for what the baselines do tell us.
