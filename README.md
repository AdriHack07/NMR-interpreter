# NMR interpreter

Give it a 1H NMR spectrum and the molecular formula; get back the five most
likely molecules, each with a probability.

This repository is the **harness**: the data, the frozen test set, the fixed
scorer, and the contract a model has to satisfy. Models come and go; the
harness does not change, so every result stays comparable.

```
src/nmr/
  data/schema.py         the one data format: Peak, Spectrum, Record
  data/sources.py        readers that turn each raw dataset into Records
  representations/
    inputs.py            ways to show a spectrum to a model   (swappable)
    outputs.py           ways to write a molecule for a model (swappable)
  chem/checkers.py       RDKit validity, formula match, proton count, Tanimoto
  models/base.py         the model contract
  models/baselines.py    the two reference models
  eval/evaluate.py       the fixed scorer — the only thing that grades a model
scripts/
  download_data.py       fetch the raw datasets
  build_datasets.py      convert them and freeze the test set
  run_eval.py            train a model and score it
splits/                  the manifest that pins the frozen test set
tests/                   tests for the harness itself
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
| `data/processed/train_experimental.parquet` | 189,508 | NMRTrans train + validation. |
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

## What the scorer measures

`top1`, `top3`, `top5` accuracy, plus:

- `valid_smiles` — can RDKit read the candidates
- `formula_match` — do they have the given molecular formula
- `integration_consistent` — do their proton counts fit the reported integrals
- `mean_top1_tanimoto`, `mean_best_of_5_tanimoto` — how close a wrong answer
  came (ECFP4), so partial credit is visible
- `ece` — calibration: are the probabilities honest
- `coverage` — how often the model answered at all

Results land in `results/<model>-<timestamp>.json` and one line per run in
`results/leaderboard.jsonl`.

## Where the baselines stand

Trained on `train_experimental.parquet` (189,508 spectra), scored on the full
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

## Design notes

- Downloaded files are untrusted. `data/sources.py` inspects a pickle's opcodes
  and refuses to load one that could run code.
- NMRShiftDB2 stores one shift per assigned proton; protons on the same atom
  are collapsed into one peak with an integration.
- Experimental peak lists routinely omit OH and NH protons, so
  `integration_consistent` only requires the candidate to have *at least* as
  many protons as the spectrum reports.
