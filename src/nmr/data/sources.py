"""Readers that turn each downloaded dataset into canonical Records.

Each reader takes the path of the raw file (exactly as `scripts/download_data.py`
saved it) and yields `Record`s. Nothing else in the project knows what the raw
files look like.
"""

from __future__ import annotations

import io
import json
import pickle
import pickletools
import re
import zipfile
from pathlib import Path
from typing import Any, Iterator

from .schema import Peak, Record, Spectrum, parse_multiplicity


# --------------------------------------------------------------------------
# NMRTrans-Data (experimental, peak lists parsed out of papers)
# --------------------------------------------------------------------------

def _safe_pickle_load(path: Path) -> Any:
    """Load a pickle only if it contains data and no code.

    The NMRTrans caches are plain lists of dicts. We check the opcode stream
    first and refuse anything that would import or construct objects, so a
    downloaded file cannot run code on import.
    """
    raw = path.read_bytes()
    if path.suffix == ".lz4" or path.name.endswith(".pkl.lz4"):
        import lz4.frame

        raw = lz4.frame.decompress(raw)
    forbidden = {"GLOBAL", "STACK_GLOBAL", "REDUCE", "INST", "OBJ", "NEWOBJ",
                 "NEWOBJ_EX", "BUILD", "EXT1", "EXT2", "EXT4"}
    import io

    for op, _arg, _pos in pickletools.genops(io.BytesIO(raw)):
        if op.name in forbidden:
            raise ValueError(
                f"{path} contains the pickle opcode {op.name}, which can run "
                "code. Refusing to load it."
            )
    return pickle.loads(raw)


def read_nmrtrans(path: str | Path) -> Iterator[Record]:
    """One of train.pkl.lz4 / val.pkl.lz4 / test.pkl.lz4."""
    path = Path(path)
    split = path.name.split(".")[0]
    for entry in _safe_pickle_load(path):
        try:
            tokenized = json.loads(entry["tokenized_input"])
        except (KeyError, json.JSONDecodeError):
            continue
        peaks = []
        for item in tokenized.get("1HNMR") or ():
            # [shift, half-width, multiplicity, "2H", [J, ...]]
            try:
                shift, width, mult, n_h, js = item
            except (ValueError, TypeError):
                continue
            peaks.append(
                Peak(
                    shift=float(shift),
                    n_h=_parse_n_h(n_h),
                    multiplicity=parse_multiplicity(mult),
                    j_values=tuple(float(j) for j in js or ()),
                    width=float(width or 0.0),
                )
            )
        if not peaks:
            continue
        yield Record(
            record_id=f"nmrtrans-{split}-{entry.get('id')}",
            source="nmrtrans",
            smiles=str(entry["smiles"]),
            simulated=False,
            spectrum=Spectrum(
                peaks=tuple(peaks),
                molecular_formula=entry.get("molecular_formula"),
                meta={"split": split},
            ),
        )


def _parse_n_h(value: Any) -> float | None:
    if value is None:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)", str(value))
    return float(match.group(1)) if match else None


# --------------------------------------------------------------------------
# NMRShiftDB2 (experimental, assigned shifts per proton)
# --------------------------------------------------------------------------

def read_nmrshiftdb2(path: str | Path, max_spectra_per_molecule: int = 1) -> Iterator[Record]:
    """nmrshiftdb2.parquet. Each 'Spectrum 1H n' cell holds one shift per
    assigned proton as 'shift;intensity;atom_index|'. Protons on the same atom
    are collapsed into one peak with an integration."""
    import pandas as pd

    frame = pd.read_parquet(path)
    columns = [c for c in frame.columns if re.fullmatch(r"Spectrum 1H \d+", c)]
    columns.sort(key=lambda c: int(c.rsplit(" ", 1)[1]))
    for row in frame.to_dict("records"):
        smiles = row.get("SMILES")
        if not isinstance(smiles, str) or not smiles:
            continue
        taken = 0
        for column in columns:
            cell = row.get(column)
            if not isinstance(cell, str) or not cell.strip():
                continue
            peaks = _parse_shiftdb_cell(cell)
            if not peaks:
                continue
            yield Record(
                record_id=f"nmrshiftdb2-{row.get('nmrshiftdb2 ID')}-{column.rsplit(' ', 1)[1]}",
                source="nmrshiftdb2",
                smiles=smiles,
                simulated=False,
                spectrum=Spectrum(
                    peaks=peaks,
                    molecular_formula=None,  # recomputed from SMILES at build time
                    solvent=_clean(row.get("Solvent")),
                    field_mhz=_to_float(row.get("Field Strength [MHz]")),
                    meta={"nmrshiftdb2_id": str(row.get("nmrshiftdb2 ID"))},
                ),
            )
            taken += 1
            if taken >= max_spectra_per_molecule:
                break


def _parse_shiftdb_cell(cell: str) -> tuple[Peak, ...]:
    by_atom: dict[str, list[float]] = {}
    order: list[str] = []
    for item in cell.split("|"):
        parts = item.split(";")
        if len(parts) < 3:
            continue
        try:
            shift = float(parts[0])
        except ValueError:
            continue
        atom = parts[2].strip()
        if atom not in by_atom:
            by_atom[atom] = []
            order.append(atom)
        by_atom[atom].append(shift)
    peaks = [
        Peak(shift=sum(shifts) / len(shifts), n_h=float(len(shifts)))
        for atom in order
        for shifts in (by_atom[atom],)
    ]
    return tuple(sorted(peaks, key=lambda p: -p.shift))


def _clean(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    # NMRShiftDB writes solvents as "0:Chloroform-D1 (CDCl3)"
    value = re.sub(r"^\d+:", "", value).strip()
    return value or None


def _to_float(value: Any) -> float | None:
    try:
        return float(str(value).split()[0])
    except (TypeError, ValueError, IndexError):
        return None


# --------------------------------------------------------------------------
# NMRBank (experimental, LLM-extracted from papers; has a confidence score)
# --------------------------------------------------------------------------

_SHIFT_BLOCK = re.compile(
    r"(?P<shift>\d+\.?\d*)\s*(?:[-–—]\s*(?P<shift2>\d+\.?\d*))?\s*"
    r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)"
)


def read_nmrbank(path: str | Path, min_confidence: float = 0.8) -> Iterator[Record]:
    """The NMRBank json (optionally still zipped). Entries below
    `min_confidence` are dropped."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".json"))
            with archive.open(name) as handle:
                yield from _nmrbank_entries(
                    io.TextIOWrapper(handle, encoding="utf-8"), min_confidence
                )
        return
    with path.open(encoding="utf-8") as handle:
        yield from _nmrbank_entries(handle, min_confidence)


def _nmrbank_entries(handle, min_confidence: float) -> Iterator[Record]:
    for index, entry in enumerate(_iter_json_objects(handle)):
        smiles = entry.get("SMILES")
        shift_text = entry.get("1H NMR chemical shifts")
        if not smiles or not shift_text:
            continue
        confidence = _confidence(entry)
        if confidence is not None and confidence < min_confidence:
            continue
        peaks = parse_shift_text(shift_text)
        if not peaks:
            continue
        yield Record(
            record_id=f"nmrbank-{entry.get('PMC accession number (PMCID)', index)}-{index}",
            source="nmrbank",
            smiles=str(smiles),
            simulated=False,
            spectrum=Spectrum(
                peaks=peaks,
                molecular_formula=None,
                solvent=_solvent_from_conditions(entry.get("1H NMR conditions")),
                field_mhz=_field_from_conditions(entry.get("1H NMR conditions")),
                meta={"confidence": confidence},
            ),
        )


def _iter_json_objects(handle) -> Iterator[dict[str, Any]]:
    """NMRBank ships both a JSON array and a JSON-Lines file. JSON Lines is
    read a line at a time, so the 224 MB file never lands in memory whole."""
    first = handle.readline()
    stripped = first.strip()
    if stripped.startswith("[") or stripped in ("", "{"):
        yield from json.loads(first + handle.read())
        return
    yield json.loads(stripped)
    for line in handle:
        line = line.strip()
        if line:
            yield json.loads(line)


def _confidence(entry: dict[str, Any]) -> float | None:
    for key, value in entry.items():
        if "onfidence" in key:
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def parse_shift_text(text: str) -> tuple[Peak, ...]:
    """Turn '1.55 (d, 3H, J = 6.7 Hz), 2.29 (s, 3H)' into peaks."""
    peaks: list[Peak] = []
    for match in _SHIFT_BLOCK.finditer(text):
        try:
            low = float(match.group("shift"))
        except (TypeError, ValueError):
            continue
        high = match.group("shift2")
        if high:
            try:
                high_value = float(high)
            except ValueError:
                high_value = low
            shift, width = (low + high_value) / 2, abs(high_value - low) / 2
        else:
            shift, width = low, 0.0
        inner = match.group(3)
        fields = [f.strip() for f in inner.split(",")]
        multiplicity = None
        n_h = None
        j_values: list[float] = []
        for part in fields:
            if re.fullmatch(r"[0-9]*\.?[0-9]*\s*H", part, flags=re.I):
                n_h = _parse_n_h(part)
            elif part.lower().startswith("j"):
                j_values.extend(float(j) for j in re.findall(r"\d+\.?\d*", part))
            elif multiplicity is None and re.fullmatch(r"[a-z\s.]+", part, flags=re.I):
                multiplicity = parse_multiplicity(part)
        peaks.append(
            Peak(
                shift=shift,
                n_h=n_h,
                multiplicity=multiplicity,
                j_values=tuple(j_values),
                width=width,
            )
        )
    return tuple(peaks)


def _solvent_from_conditions(conditions: Any) -> str | None:
    if not isinstance(conditions, str):
        return None
    parts = [p.strip() for p in conditions.split(",")]
    for part in parts:
        if "hz" not in part.lower() and part:
            return part
    return None


def _field_from_conditions(conditions: Any) -> float | None:
    if not isinstance(conditions, str):
        return None
    match = re.search(r"(\d+\.?\d*)\s*MHz", conditions, flags=re.I)
    return float(match.group(1)) if match else None


# --------------------------------------------------------------------------
# IBM multimodal spectroscopic dataset (simulated)
# --------------------------------------------------------------------------

def read_ibm_parquet(path: str | Path, keep_raw: bool = False) -> Iterator[Record]:
    """One parquet shard of the IBM multimodal dataset."""
    import pandas as pd

    columns = ["smiles", "molecular_formula", "h_nmr_peaks"]
    if keep_raw:
        columns.append("h_nmr_spectra")
    frame = pd.read_parquet(path, columns=columns)
    stem = Path(path).stem
    for index, row in enumerate(frame.to_dict("records")):
        entries = row.get("h_nmr_peaks")
        if entries is None or len(entries) == 0:
            continue
        peaks = []
        for item in entries:
            shift = item.get("centroid", item.get("delta"))
            if shift is None:
                continue
            j_values = tuple(
                float(j)
                for j in str(item.get("j_values") or "").split("_")
                if j.strip()
            )
            range_min = item.get("rangeMin")
            range_max = item.get("rangeMax")
            width = (
                abs(float(range_max) - float(range_min)) / 2
                if range_min is not None and range_max is not None
                else 0.0
            )
            peaks.append(
                Peak(
                    shift=float(shift),
                    n_h=_parse_n_h(item.get("nH")),
                    multiplicity=parse_multiplicity(item.get("category")),
                    j_values=j_values,
                    width=width,
                )
            )
        if not peaks:
            continue
        spectrum = Spectrum(
            peaks=tuple(peaks),
            molecular_formula=row.get("molecular_formula"),
            solvent="CDCl3",
            meta={"shard": stem},
        )
        yield Record(
            record_id=f"ibm-{stem}-{index}",
            source="ibm_simulated",
            smiles=str(row["smiles"]),
            simulated=True,
            spectrum=spectrum,
        )


READERS = {
    "nmrtrans": read_nmrtrans,
    "nmrshiftdb2": read_nmrshiftdb2,
    "nmrbank": read_nmrbank,
    "ibm_simulated": read_ibm_parquet,
}

__all__ = ["READERS", "parse_shift_text", "read_ibm_parquet", "read_nmrbank",
           "read_nmrshiftdb2", "read_nmrtrans"]
