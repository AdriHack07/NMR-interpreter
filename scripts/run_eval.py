#!/usr/bin/env python3
"""Train a model and score it on the frozen experimental test set.

    python scripts/run_eval.py --model peak_retrieval
    python scripts/run_eval.py --model peak_retrieval --train data/processed/train_simulated.parquet
    python scripts/run_eval.py --model formula_prior --limit 2000

Results are written to results/<model>-<timestamp>.json and appended to
results/leaderboard.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.data.schema import load_records  # noqa: E402
from nmr.eval.evaluate import evaluate, training_skeletons  # noqa: E402
from nmr.registry import discover, get_model  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="peak_retrieval",
                        help="any registered model; --list shows them")
    parser.add_argument("--list", action="store_true",
                        help="list the registered models and exit")
    parser.add_argument("--train", nargs="*",
                        default=["data/processed/train_experimental.parquet"])
    parser.add_argument("--test", default="data/processed/test_experimental.parquet")
    parser.add_argument("--limit", type=int, default=0,
                        help="score only the first N test spectra")
    parser.add_argument("--sanity-filter", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="apply the hard chemistry filter to every "
                             "candidate before ranking (default on); "
                             "--no-sanity-filter scores as scorer v2 did")
    parser.add_argument("--results", default="results")
    parser.add_argument("--param", nargs="*", default=[],
                        help="model hyperparameters, as name=value")
    args = parser.parse_args(argv)

    registry = discover()
    if args.list:
        for name, cls in sorted(registry.items()):
            print(f"{name:32s} {getattr(cls, 'family', '?'):20s} "
                  f"{cls.input_representation} -> {cls.output_representation}")
        return 0

    params = {}
    for item in args.param:
        name, _, value = item.partition("=")
        params[name] = json.loads(value) if value[:1] in "0123456789[{\"-tfn" else value

    train_records = []
    for path in args.train:
        full = ROOT / path if not Path(path).is_absolute() else Path(path)
        if not full.exists():
            print(f"missing training file {full}")
            return 1
        train_records += load_records(full)
    test_path = ROOT / args.test if not Path(args.test).is_absolute() else Path(args.test)
    test_records = load_records(test_path)
    if args.limit:
        test_records = test_records[: args.limit]

    print(f"{len(train_records)} training spectra, {len(test_records)} test spectra")
    model = get_model(args.model)(**params)
    started = time.time()
    model.fit(train_records)
    print(f"fitted in {time.time() - started:.1f}s")

    report = evaluate(
        model, test_records,
        dataset_name=Path(args.test).stem,
        progress_every=max(1000, len(test_records) // 10 or 1),
        known_skeletons=training_skeletons(train_records),
        sanity_filter=args.sanity_filter,
    )
    report.dataset["train_files"] = list(args.train)
    report.dataset["train_spectra"] = len(train_records)
    report.model["hyperparameters"] = params

    results = ROOT / args.results
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = report.save(results / f"{args.model}-{stamp}.json")
    if args.limit:
        # A score from the first N spectra of a file ordered by source is not
        # comparable with a score from all of it, and the leaderboard had both
        # kinds of row with nothing to tell them apart. The full report is
        # still written out above.
        print(f"--limit {args.limit} was used, so this run is not appended to "
              "the leaderboard")
    else:
        with (results / "leaderboard.jsonl").open("a") as handle:
            handle.write(json.dumps({"timestamp": stamp, "confirmed": True,
                                     **report.model, **report.metrics},
                                    sort_keys=True) + "\n")
    print(report.to_json())
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
