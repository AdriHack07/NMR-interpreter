#!/usr/bin/env python3
"""Turn the raw downloads into the project's canonical parquet files and
freeze the experimental test set.

    python scripts/build_datasets.py

Writes to data/processed/:
    test_experimental.parquet   NMRTrans test split + NMRShiftDB2 1H
    train_experimental.parquet  NMRTrans train+val, test molecules removed
    val_experimental.parquet    a slice held out of the above, for tuning
    train_nmrbank.parquet       NMRBank, confidence > 0.8, test molecules removed
    train_simulated.parquet     IBM simulated shards, test molecules removed
and splits/test_experimental.json, the manifest that pins the frozen test set.

The rule the whole project depends on: a molecule in the frozen test set
appears in no training file. Matching is by InChIKey, so stereoisomers and
salt forms of a test molecule are removed too (first block of the key).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.chem.checkers import inchikey, molecular_formula  # noqa: E402
from nmr.data import sources  # noqa: E402
from nmr.data.schema import Record, Spectrum, records_to_frame  # noqa: E402


def _keys(smiles_list: list[str], workers: int) -> dict[str, tuple[str | None, str | None]]:
    """InChIKey and molecular formula for each unique SMILES."""
    unique = sorted(set(smiles_list))
    if workers > 1 and len(unique) > 2000:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_key_one, unique, chunksize=500))
    else:
        results = [_key_one(s) for s in unique]
    return dict(zip(unique, results))


def _key_one(smiles: str) -> tuple[str | None, str | None]:
    return inchikey(smiles), molecular_formula(smiles)


def annotate(records: list[Record], workers: int) -> list[Record]:
    """Fill in InChIKey, and the molecular formula where the source lacked one."""
    lookup = _keys([r.smiles for r in records], workers)
    out: list[Record] = []
    for record in records:
        key, formula = lookup.get(record.smiles, (None, None))
        if key is None:
            continue  # RDKit could not read the molecule: drop it
        spectrum = record.spectrum
        if not spectrum.molecular_formula and formula:
            spectrum = Spectrum(
                peaks=spectrum.peaks,
                molecular_formula=formula,
                solvent=spectrum.solvent,
                field_mhz=spectrum.field_mhz,
                raw_intensities=spectrum.raw_intensities,
                ppm_axis=spectrum.ppm_axis,
                meta=spectrum.meta,
            )
        out.append(
            Record(
                record_id=record.record_id,
                source=record.source,
                smiles=record.smiles,
                spectrum=spectrum,
                simulated=record.simulated,
                inchikey=key,
            )
        )
    return out


def skeleton(key: str | None) -> str | None:
    """First block of an InChIKey: the connectivity, ignoring stereochemistry."""
    return key.split("-")[0] if key else None


def drop_test_molecules(records: Iterable[Record], banned: set[str]) -> list[Record]:
    return [r for r in records if skeleton(r.inchikey) not in banned]


def hold_out(records: list[Record], size: int) -> tuple[list[Record], list[Record]]:
    """Split a validation set off the training pool, by molecular skeleton.

    Tuning happens here, never on the frozen test set. The split is by
    skeleton and by hash, so it is the same on every machine and a molecule is
    never on both sides.
    """
    if size <= 0 or size >= len(records):
        return records, []
    skeletons = sorted({skeleton(r.inchikey) for r in records if r.inchikey})
    chosen: set[str] = set()
    for key in sorted(skeletons, key=lambda k: hashlib.sha256(k.encode()).hexdigest()):
        if len(chosen) >= size:
            break
        chosen.add(key)
    train = [r for r in records if skeleton(r.inchikey) not in chosen]
    validation = [r for r in records if skeleton(r.inchikey) in chosen]
    return train, validation


def write(records: list[Record], path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = records_to_frame(records)
    frame.to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    unique = frame["inchikey"].nunique() if len(frame) else 0
    print(f"  {path.name}: {len(frame)} spectra, {unique} molecules, "
          f"sha256 {digest[:16]}")
    return {
        "file": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "n_spectra": int(len(frame)),
        "n_molecules": int(unique),
        "sha256": digest,
    }


def ibm_shards(raw: Path) -> Iterator[Path]:
    ibm = raw / "ibm"
    if not ibm.is_dir():
        return
    yield from sorted(ibm.glob("*.parquet"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-size", type=int, default=4000,
                        help="spectra held out of training for tuning")
    parser.add_argument("--limit", type=int, default=0,
                        help="cap records per source, for a quick dry run")
    args = parser.parse_args(argv)

    raw = ROOT / args.raw if not Path(args.raw).is_absolute() else Path(args.raw)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    splits = ROOT / args.splits if not Path(args.splits).is_absolute() else Path(args.splits)

    def take(iterator):
        records = []
        for record in iterator:
            records.append(record)
            if args.limit and len(records) >= args.limit:
                break
        return records

    print("reading the frozen test sources")
    test: list[Record] = []
    nmrtrans_test = raw / "nmrtrans/test.pkl.lz4"
    if nmrtrans_test.exists():
        test += take(sources.read_nmrtrans(nmrtrans_test))
    shiftdb = raw / "nmrshiftdb2/nmrshiftdb2.parquet"
    if shiftdb.exists():
        test += take(sources.read_nmrshiftdb2(shiftdb))
    if not test:
        print("no test sources found: run scripts/download_data.py first")
        return 1
    test = annotate(test, args.workers)
    banned = {skeleton(r.inchikey) for r in test}
    banned.discard(None)
    print(f"  {len(test)} test spectra over {len(banned)} molecular skeletons")

    manifest: dict[str, object] = {"frozen_test": {}, "training": {}}
    manifest["frozen_test"] = write(test, out / "test_experimental.parquet")

    print("reading the training sources")
    train: list[Record] = []
    for name in ("train", "val"):
        path = raw / f"nmrtrans/{name}.pkl.lz4"
        if path.exists():
            train += take(sources.read_nmrtrans(path))
    if train:
        train = drop_test_molecules(annotate(train, args.workers), banned)
        train, validation = hold_out(train, args.val_size)
        manifest["training"]["experimental"] = write(
            train, out / "train_experimental.parquet"
        )
        manifest["training"]["validation"] = write(
            validation, out / "val_experimental.parquet"
        )

    nmrbank = raw / "nmrbank/nmrbank_confidence_0.8.zip"
    if nmrbank.exists():
        bank = take(sources.read_nmrbank(nmrbank))
        bank = drop_test_molecules(annotate(bank, args.workers), banned)
        manifest["training"]["nmrbank"] = write(bank, out / "train_nmrbank.parquet")

    simulated: list[Record] = []
    for shard in ibm_shards(raw):
        simulated += take(sources.read_ibm_parquet(shard))
    if simulated:
        simulated = drop_test_molecules(annotate(simulated, args.workers), banned)
        manifest["training"]["simulated"] = write(
            simulated, out / "train_simulated.parquet"
        )

    splits.mkdir(parents=True, exist_ok=True)
    manifest["banned_skeletons"] = len(banned)
    manifest["note"] = (
        "The frozen test set is scored by src/nmr/eval/evaluate.py and nothing "
        "else. No molecule here, in any stereochemistry or salt form, appears "
        "in any training file."
    )
    (splits / "test_experimental.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    (splits / "test_skeletons.txt").write_text(
        "\n".join(sorted(k for k in banned if k)) + "\n"
    )
    print(f"wrote {splits / 'test_experimental.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
