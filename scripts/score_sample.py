#!/usr/bin/env python3
"""Score a model on the same frozen-test sample the agent loop uses.

    python scripts/score_sample.py --model peakformer_formula_decoder \
        --sample 4000 --workers 4

Why this exists beside `run_eval.py`: the loop's `--search-sample N` scores on
`random.Random(20261222).sample(test, N)`, and every number on the research
status page comes from that exact sample, so a hand-built model has to be
scored on the same spectra to be comparable. `run_eval.py --limit` would take
the first N rows instead, and the frozen file is ordered by source, so its
first rows are all NMRTrans.

The predictions are made in worker processes (one BLAS thread each, which is
faster on a many-core machine than one process with many threads) and then
handed to the real scorer, so the metrics are scorer v3's own, strata
included. Nothing here touches the test molecules except to score against
them.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.data.schema import load_records  # noqa: E402
from nmr.eval.evaluate import evaluate, training_skeletons  # noqa: E402
from nmr.models.base import Candidate  # noqa: E402
from nmr.registry import get_model  # noqa: E402

SAMPLE_SEED = 20261222  # must match nmr.agent.loop.LoopConfig.sample_seed

_STATE: dict = {}


def _init(model_name: str, params: dict, threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    model = get_model(model_name)(**params)
    model.fit([])
    _STATE["model"] = model


def _predict(item):
    index, spectrum = item
    try:
        candidates = _STATE["model"].predict(spectrum, top_k=5)
    except Exception as error:  # one bad spectrum must not lose the run
        return index, [], f"{type(error).__name__}: {error}"
    return index, [(c.smiles, float(c.probability)) for c in candidates], ""


class _Replay:
    """A model that answers from a table of predictions already made."""

    name = "replay"
    input_representation = "peak_set"
    output_representation = "smiles"
    family = "replay"

    def __init__(self, table: dict[int, list[tuple[str, float]]],
                 index_of: dict[int, int]):
        self.table = table
        #: id(spectrum) -> its place in the sample, so the replay does not
        #: depend on the scorer asking in the order it was given.
        self.index_of = index_of

    def fit(self, records):
        return self

    def predict(self, spectrum, top_k: int = 5):
        index = self.index_of.get(id(spectrum))
        if index is None:
            return []
        return [Candidate(smiles=s, probability=p)
                for s, p in self.table.get(index, [])[:top_k]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--test", default="data/proc/test_experimental.parquet")
    parser.add_argument("--train", default="data/proc/train_experimental.parquet")
    parser.add_argument("--sample", type=int, default=4000)
    parser.add_argument("--offset", type=int, default=0,
                        help="skip the first N of the sample (for a quick look)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--param", nargs="*", default=[])
    parser.add_argument("--out", default="")
    parser.add_argument("--sanity-filter", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--no-skeletons", action="store_true",
                        help="skip loading the training file (no novelty rate)")
    args = parser.parse_args(argv)

    params = {}
    for item in args.param:
        name, _, value = item.partition("=")
        try:
            params[name] = json.loads(value)
        except json.JSONDecodeError:
            params[name] = value

    test = load_records(ROOT / args.test)
    sample = random.Random(SAMPLE_SEED).sample(test, min(args.sample, len(test)))
    if args.offset:
        sample = sample[args.offset:]
    print(f"{len(sample)} spectra from the frozen test set "
          f"(seed {SAMPLE_SEED})", flush=True)

    known = None
    if not args.no_skeletons:
        known = training_skeletons(load_records(ROOT / args.train))

    items = [(i, record.spectrum) for i, record in enumerate(sample)]
    started = time.time()
    table: dict[int, list[tuple[str, float]]] = {}
    errors: dict[str, int] = {}
    if args.workers > 1:
        import multiprocessing as mp

        context = mp.get_context("fork")
        with context.Pool(args.workers, initializer=_init,
                          initargs=(args.model, params, args.threads)) as pool:
            for n, (index, candidates, error) in enumerate(
                    pool.imap_unordered(_predict, items, chunksize=4), start=1):
                table[index] = candidates
                if error:
                    errors[error] = errors.get(error, 0) + 1
                if n % 200 == 0:
                    rate = n / (time.time() - started)
                    left = (len(items) - n) / max(rate, 1e-6) / 60
                    print(f"  {n}/{len(items)} predicted "
                          f"({rate:.1f}/s, {left:.0f} min left)", flush=True)
    else:
        _init(args.model, params, args.threads)
        for n, item in enumerate(items, start=1):
            index, candidates, error = _predict(item)
            table[index] = candidates
            if error:
                errors[error] = errors.get(error, 0) + 1
            if n % 50 == 0:
                print(f"  {n}/{len(items)}", flush=True)
    print(f"predicted in {(time.time()-started)/60:.1f} min", flush=True)
    for error, count in sorted(errors.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  {count} x {error}", flush=True)

    replay = _Replay(table, {id(r.spectrum): i
                             for i, r in enumerate(sample)})
    report = evaluate(replay, sample, dataset_name="frozen_sample",
                      known_skeletons=known, sanity_filter=args.sanity_filter)
    report.model["name"] = args.model
    report.model["hyperparameters"] = params
    report.dataset["sample_seed"] = SAMPLE_SEED
    report.dataset["sample_size"] = len(sample)
    metrics = report.metrics
    print(json.dumps({k: metrics[k] for k in sorted(metrics)
                      if not isinstance(metrics[k], dict)}, indent=2))
    print("strata:", json.dumps(report.strata, indent=2)[:4000])
    out = args.out or f"results/{args.model}-sample{len(sample)}-" \
                      f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path = ROOT / out
    path.parent.mkdir(parents=True, exist_ok=True)
    report.save(path)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
