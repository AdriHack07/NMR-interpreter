"""The one data format everything in this project speaks.

Every dataset is converted into `Record`s. A model never sees a raw dataset
file: it sees a `Spectrum` (the question) and, at training time, `Record`s
(question plus answer).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Sequence

import numpy as np

# Multiplicity labels we keep. Anything else is mapped to "m".
MULTIPLICITIES = ("s", "d", "t", "q", "dd", "dt", "td", "ddd", "m")


@dataclass(frozen=True)
class Peak:
    """One signal in a 1H spectrum."""

    shift: float  # centre of the signal, ppm
    n_h: float | None = None  # integration, in protons
    multiplicity: str | None = None  # "s", "d", "dd", "m", ...
    j_values: tuple[float, ...] = ()  # coupling constants, Hz
    width: float = 0.0  # half-width of the reported range, ppm

    def as_dict(self) -> dict[str, Any]:
        return {
            "shift": self.shift,
            "n_h": self.n_h,
            "multiplicity": self.multiplicity,
            "j_values": list(self.j_values),
            "width": self.width,
        }


@dataclass(frozen=True)
class Spectrum:
    """What a model is given. Contains no information about the answer
    beyond the molecular formula, which the task assumes is known."""

    peaks: tuple[Peak, ...]
    molecular_formula: str | None = None
    solvent: str | None = None
    field_mhz: float | None = None
    # Optional raw intensity vector (e.g. the IBM dataset's 10k-point trace)
    # together with the ppm axis it was sampled on.
    raw_intensities: np.ndarray | None = None
    ppm_axis: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def total_h(self) -> float:
        return float(sum(p.n_h or 0.0 for p in self.peaks))


@dataclass(frozen=True)
class Record:
    """A spectrum with its known molecule. Training and evaluation data."""

    record_id: str
    source: str  # "nmrtrans", "nmrshiftdb2", "ibm_simulated", "nmrbank"
    smiles: str
    spectrum: Spectrum
    simulated: bool  # True if the spectrum was predicted, not measured
    inchikey: str | None = None  # filled in by build_datasets.py

    @property
    def molecular_formula(self) -> str | None:
        return self.spectrum.molecular_formula


def parse_multiplicity(raw: str | None) -> str | None:
    """Normalise a multiplicity label to one of MULTIPLICITIES."""
    if raw is None:
        return None
    token = str(raw).strip().lower().replace(".", "").replace(" ", "")
    if not token:
        return None
    if token in MULTIPLICITIES:
        return token
    # "br s", "sept", "2 m", "ddt" ... -> keep the leading letters we know
    letters = "".join(c for c in token if c in "sdtq")
    if letters in MULTIPLICITIES:
        return letters
    return "m"


def record_to_row(rec: Record) -> dict[str, Any]:
    """Flatten a Record into something parquet can hold."""
    sp = rec.spectrum
    return {
        "record_id": rec.record_id,
        "source": rec.source,
        "smiles": rec.smiles,
        "inchikey": rec.inchikey,
        "simulated": rec.simulated,
        "molecular_formula": sp.molecular_formula,
        "solvent": sp.solvent,
        "field_mhz": sp.field_mhz,
        "peaks": json.dumps([p.as_dict() for p in sp.peaks]),
        "meta": json.dumps(sp.meta or {}),
    }


def row_to_record(row: dict[str, Any]) -> Record:
    peaks = tuple(
        Peak(
            shift=float(p["shift"]),
            n_h=None if p.get("n_h") is None else float(p["n_h"]),
            multiplicity=p.get("multiplicity"),
            j_values=tuple(float(j) for j in p.get("j_values") or ()),
            width=float(p.get("width") or 0.0),
        )
        for p in json.loads(row["peaks"])
    )
    spectrum = Spectrum(
        peaks=peaks,
        molecular_formula=_none_if_nan(row.get("molecular_formula")),
        solvent=_none_if_nan(row.get("solvent")),
        field_mhz=_none_if_nan(row.get("field_mhz")),
        meta=json.loads(row.get("meta") or "{}"),
    )
    return Record(
        record_id=str(row["record_id"]),
        source=str(row["source"]),
        smiles=str(row["smiles"]),
        spectrum=spectrum,
        simulated=bool(row["simulated"]),
        inchikey=_none_if_nan(row.get("inchikey")),
    )


def _none_if_nan(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, str) and not value:
        return None
    return value


def records_to_frame(records: Iterable[Record]):
    import pandas as pd

    return pd.DataFrame([record_to_row(r) for r in records])


def load_records(path: str | "os.PathLike[str]") -> list[Record]:  # noqa: F821
    """Read a canonical parquet file back into Records."""
    import pandas as pd

    frame = pd.read_parquet(path)
    return [row_to_record(row) for row in frame.to_dict("records")]


def iter_records(paths: Sequence[str]) -> Iterable[Record]:
    for path in paths:
        yield from load_records(path)


__all__ = [
    "MULTIPLICITIES",
    "Peak",
    "Record",
    "Spectrum",
    "asdict",
    "iter_records",
    "load_records",
    "parse_multiplicity",
    "record_to_row",
    "records_to_frame",
    "row_to_record",
]
