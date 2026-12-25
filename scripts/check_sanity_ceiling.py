#!/usr/bin/env python3
"""Measure every chemistry sanity rule against real molecules.

    python scripts/check_sanity_ceiling.py
    python scripts/check_sanity_ceiling.py --limit 2000 --json results/sanity_ceiling.json

A filter that removes true answers costs accuracy directly, so no rule belongs
in `DEFAULT_RULE_NAMES` until this script says real molecules practically never
break it. For every rule in `src/nmr/chem/sanity.py` it reports the share of
the frozen test set's own true molecules that pass, overall and per source.

Reading it: a rule at 1.0000 costs nothing and can only remove nonsense. A
rule below that is removing real chemistry, and the gap is the accuracy it
would cost at best. That is how `integration_mismatch` was ruled out.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.chem import sanity  # noqa: E402
from nmr.data.schema import load_records  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",
                        default="data/processed/test_experimental.parquet")
    parser.add_argument("--limit", type=int, default=0,
                        help="only the first N spectra, for a quick look")
    parser.add_argument("--json", default="",
                        help="also write the table to this file")
    args = parser.parse_args(argv)

    path = ROOT / args.test if not Path(args.test).is_absolute() else Path(args.test)
    if not path.exists():
        print(f"missing {path}: run scripts/build_datasets.py first")
        return 1
    records = load_records(path)
    if args.limit:
        records = records[: args.limit]
    print(f"{len(records)} true molecules from {path.name}")

    sources = sorted({r.source for r in records})
    passes: dict[str, Counter] = {
        rule.name: Counter() for rule in sanity.ALL_RULES
    }
    totals: Counter = Counter()
    examples: dict[str, list[str]] = {}

    for record in records:
        totals["all"] += 1
        totals[record.source] += 1
        for rule in sanity.ALL_RULES:
            verdict = sanity.check(record.smiles, record.spectrum, (rule,))
            if verdict.ok:
                passes[rule.name]["all"] += 1
                passes[rule.name][record.source] += 1
            elif len(examples.setdefault(rule.name, [])) < 3:
                examples[rule.name].append(f"{record.smiles} — {verdict.reason}")

    table = {}
    width = max(len(r.name) for r in sanity.ALL_RULES)
    header = f"{'rule':{width}}  {'on':3}  {'all':>8}  " + "  ".join(
        f"{s:>12}" for s in sources)
    print()
    print(header)
    print("-" * len(header))
    for rule in sanity.ALL_RULES:
        row = {
            "kind": rule.kind,
            "default": rule.name in sanity.DEFAULT_RULE_NAMES,
            "pass_rate": {
                key: passes[rule.name][key] / totals[key]
                for key in ("all", *sources) if totals[key]
            },
            "examples_of_real_molecules_it_removes": examples.get(rule.name, []),
        }
        table[rule.name] = row
        on = "yes" if row["default"] else "no"
        cells = "  ".join(f"{row['pass_rate'].get(s, 0.0):12.4f}" for s in sources)
        print(f"{rule.name:{width}}  {on:3}  "
              f"{row['pass_rate']['all']:8.4f}  {cells}")

    print()
    for rule in sanity.ALL_RULES:
        if table[rule.name]["pass_rate"]["all"] < 1.0 and examples.get(rule.name):
            print(f"{rule.name} removes real molecules, for example:")
            for line in examples[rule.name]:
                print(f"    {line}")

    combined = sum(
        1 for record in records
        if sanity.check(record.smiles, record.spectrum).ok
    )
    print()
    print(f"the default filter as a whole passes {combined}/{len(records)} "
          f"= {combined / len(records):.4%} of real molecules")

    if args.json:
        out = ROOT / args.json if not Path(args.json).is_absolute() else Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(
            {"n_molecules": len(records), "dataset": path.name,
             "default_filter_pass_rate": combined / len(records),
             "rules": table}, indent=2, sort_keys=True) + "\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
