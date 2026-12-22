#!/usr/bin/env python3
"""Download the raw datasets into data/raw/.

Usage:
    python scripts/download_data.py                 # everything but the 10 GB IBM archive
    python scripts/download_data.py --include ibm   # add the IBM archive too
    python scripts/download_data.py --list

Every file is fetched from a stable URL and nothing is unpickled or unzipped
here; the readers in src/nmr/data/sources.py do that, and they refuse pickles
that contain code.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/datasets"

# name -> (url, destination relative to data/raw, approximate size)
FILES: dict[str, tuple[str, str, str]] = {
    "nmrtrans_train": (
        f"{HF}/little1d/NMRTrans-Data/resolve/main/train.pkl.lz4",
        "nmrtrans/train.pkl.lz4",
        "35 MB",
    ),
    "nmrtrans_val": (
        f"{HF}/little1d/NMRTrans-Data/resolve/main/val.pkl.lz4",
        "nmrtrans/val.pkl.lz4",
        "4 MB",
    ),
    "nmrtrans_test": (
        f"{HF}/little1d/NMRTrans-Data/resolve/main/test.pkl.lz4",
        "nmrtrans/test.pkl.lz4",
        "4 MB",
    ),
    "nmrshiftdb2": (
        f"{HF}/structure-epflai/nmrshiftdb2/resolve/main/data/nmrshiftdb2.parquet",
        "nmrshiftdb2/nmrshiftdb2.parquet",
        "10 MB",
    ),
    "nmrbank_conf08": (
        f"{HF}/sweetssweets/NMRBank/resolve/main/NMRBank/NMRBank_json_format/"
        "NMRBank_data_with_unique_SMILES_and_confidence_greater_than_0.8_91707_in_149135_json_format.zip",
        "nmrbank/nmrbank_confidence_0.8.zip",
        "27 MB",
    ),
    "ibm_example": (
        f"{HF}/introvoyz041/multimodal_spectroscopic_dataset/resolve/main/"
        "data/data/example_data/example_data_1.parquet",
        "ibm/example_data_1.parquet",
        "3 MB",
    ),
}

# Only downloaded with --include ibm. This is the full simulated training set.
OPTIONAL: dict[str, tuple[str, str, str]] = {
    "ibm": (
        "https://zenodo.org/records/11611178/files/multimodal_spectroscopic_dataset.zip",
        "ibm/multimodal_spectroscopic_dataset.zip",
        "10.4 GB",
    ),
}


def download(url: str, destination: Path, force: bool = False) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        print(f"  have {destination}")
        return destination
    print(f"  fetching {url}")
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as response, temporary.open("wb") as handle:
        digest = hashlib.sha256()
        while chunk := response.read(1 << 20):
            handle.write(chunk)
            digest.update(chunk)
    temporary.replace(destination)
    print(f"  wrote {destination} ({destination.stat().st_size / 1e6:.1f} MB, "
          f"sha256 {digest.hexdigest()[:16]})")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw", help="where to put the files")
    parser.add_argument("--include", nargs="*", default=[],
                        choices=sorted(OPTIONAL), help="also download these")
    parser.add_argument("--only", nargs="*", default=None,
                        help="download only these names")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--list", action="store_true", help="list and exit")
    args = parser.parse_args(argv)

    wanted = dict(FILES)
    for name in args.include:
        wanted[name] = OPTIONAL[name]
    if args.only:
        wanted = {k: v for k, v in wanted.items() if k in set(args.only)}

    if args.list:
        for name, (url, path, size) in {**FILES, **OPTIONAL}.items():
            print(f"{name:16s} {size:>9s}  {path}")
            print(f"{'':16s} {'':>9s}  {url}")
        return 0

    root = Path(args.out)
    for name, (url, path, size) in wanted.items():
        print(f"{name} ({size})")
        download(url, root / path, force=args.force)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
