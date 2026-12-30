"""Turning a `Spectrum` into a sequence of vectors a transformer can read.

One spectrum becomes a short sequence of tokens:

  * one **global** token: how many signals there are, how many protons in
    total, the field, and the formula's double-bond equivalents — the number
    that says how many rings and pi bonds the answer has to contain;
  * one **formula** token per element present, carrying its count;
  * one **peak** token per signal: where it is, how many protons it stands
    for, its multiplicity and its coupling constants.

Every token is the same width, with a type flag and zeros in the fields that
do not apply, so the encoder is a plain transformer over a set.

Chemical shift is given three ways at once — raw, binned one-hot and a
sinusoidal code — because 0.05 ppm is the difference between two different
environments and a single scalar through one linear layer resolves it badly.
"""

from __future__ import annotations

import numpy as np

from ...data.schema import MULTIPLICITIES, Spectrum
from .tokenizer import double_bond_equivalents, parse_formula

ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "Se", "B")
SHIFT_MIN, SHIFT_MAX = -2.0, 14.0
N_SHIFT_BINS = 64
N_SIN = 8
MAX_J = 4
TYPES = 3  # global, formula, peak

_MULT_INDEX = {m: i for i, m in enumerate(MULTIPLICITIES)}

FEATURE_DIM = (
    TYPES
    + 1 + N_SHIFT_BINS + 2 * N_SIN            # shift: raw, binned, sinusoidal
    + 2                                        # n_h, has_n_h
    + len(MULTIPLICITIES) + 1                  # multiplicity, unknown flag
    + MAX_J + 2                                # J values, count, any flag
    + 1                                        # width
    + len(ELEMENTS) + 1                        # which element, count
    + 6                                        # global block
)


def _sinusoidal(shift: float) -> np.ndarray:
    """A positional code over ppm, so that nearby shifts are nearby vectors
    and far-apart ones are not aliased together."""
    scales = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0], dtype=np.float32)
    angles = np.pi * shift / scales
    return np.concatenate([np.sin(angles), np.cos(angles)]).astype(np.float32)


def featurize(spectrum: Spectrum, max_peaks: int = 40) -> np.ndarray:
    """-> float32 array of shape (n_tokens, FEATURE_DIM)."""
    formula = parse_formula(spectrum.molecular_formula)
    rows: list[np.ndarray] = []

    # --- global token -------------------------------------------------
    row = np.zeros(FEATURE_DIM, dtype=np.float32)
    row[0] = 1.0
    base = FEATURE_DIM - 6
    heavy = sum(v for k, v in formula.items() if k != "H")
    row[base + 0] = min(len(spectrum.peaks), 60) / 30.0
    row[base + 1] = min(spectrum.total_h, 60.0) / 30.0
    row[base + 2] = double_bond_equivalents(spectrum.molecular_formula) / 10.0
    row[base + 3] = heavy / 30.0
    field = spectrum.field_mhz or 0.0
    row[base + 4] = field / 600.0
    row[base + 5] = 1.0 if field else 0.0
    rows.append(row)

    # --- one token per element in the formula --------------------------
    off_el = TYPES + 1 + N_SHIFT_BINS + 2 * N_SIN + 2 + len(MULTIPLICITIES) + 1 \
        + MAX_J + 2 + 1
    for element, count in formula.items():
        if element == "H" or element not in ELEMENTS:
            continue
        row = np.zeros(FEATURE_DIM, dtype=np.float32)
        row[1] = 1.0
        row[off_el + ELEMENTS.index(element)] = 1.0
        row[off_el + len(ELEMENTS)] = min(count, 60) / 10.0
        rows.append(row)

    # --- one token per peak --------------------------------------------
    off_shift = TYPES
    off_nh = off_shift + 1 + N_SHIFT_BINS + 2 * N_SIN
    off_mult = off_nh + 2
    off_j = off_mult + len(MULTIPLICITIES) + 1
    off_width = off_j + MAX_J + 2
    peaks = sorted(spectrum.peaks, key=lambda p: -p.shift)[:max_peaks]
    for peak in peaks:
        row = np.zeros(FEATURE_DIM, dtype=np.float32)
        row[2] = 1.0
        shift = float(np.clip(peak.shift, SHIFT_MIN, SHIFT_MAX))
        row[off_shift] = shift / 10.0
        frac = (shift - SHIFT_MIN) / (SHIFT_MAX - SHIFT_MIN)
        row[off_shift + 1 + min(int(frac * N_SHIFT_BINS), N_SHIFT_BINS - 1)] = 1.0
        row[off_shift + 1 + N_SHIFT_BINS: off_shift + 1 + N_SHIFT_BINS + 2 * N_SIN] = \
            _sinusoidal(shift)
        if peak.n_h is None:
            row[off_nh + 1] = 1.0
        else:
            row[off_nh] = min(float(peak.n_h), 30.0) / 6.0
        if peak.multiplicity in _MULT_INDEX:
            row[off_mult + _MULT_INDEX[peak.multiplicity]] = 1.0
        else:
            row[off_mult + len(MULTIPLICITIES)] = 1.0
        js = sorted((float(j) for j in peak.j_values), reverse=True)[:MAX_J]
        for i, j in enumerate(js):
            row[off_j + i] = min(j, 30.0) / 10.0
        row[off_j + MAX_J] = len(js) / 4.0
        row[off_j + MAX_J + 1] = 1.0 if js else 0.0
        row[off_width] = min(float(peak.width), 2.0)
        rows.append(row)

    return np.stack(rows) if rows else np.zeros((1, FEATURE_DIM), dtype=np.float32)


def degrade(spectrum: Spectrum, rng, drop_j: float, drop_nh: float,
            merge: float, jitter: float) -> Spectrum:
    """Make a clean simulated spectrum look like a measured one.

    NMRShiftDB2, the real half of the frozen test set, reports one line per
    proton *environment*: no integration, usually no coupling constants, and
    shifts rounded. NMRTrans, which is most of the training data, reports
    both. A model trained only on NMRTrans learns to lean on two fields that
    the real half does not have, which is most of the 28-point gap between the
    two halves. These four knobs throw that information away at random during
    training so the model has to work without it.
    """
    from ...data.schema import Peak

    peaks = list(spectrum.peaks)
    if not peaks:
        return spectrum
    lose_j = rng.random() < drop_j
    lose_nh = rng.random() < drop_nh
    do_merge = rng.random() < merge
    out = []
    for peak in peaks:
        shift = peak.shift + (rng.gauss(0.0, jitter) if jitter else 0.0)
        out.append(Peak(
            shift=round(shift, 3),
            n_h=None if lose_nh else peak.n_h,
            multiplicity=None if lose_j else peak.multiplicity,
            j_values=() if lose_j else peak.j_values,
            width=peak.width,
        ))
    if do_merge:
        seen: dict[float, Peak] = {}
        for peak in out:
            key = round(peak.shift, 2)
            if key not in seen:
                seen[key] = peak
        out = list(seen.values())
    return Spectrum(
        peaks=tuple(out),
        molecular_formula=spectrum.molecular_formula,
        solvent=spectrum.solvent,
        field_mhz=spectrum.field_mhz,
        meta=spectrum.meta,
    )


__all__ = ["ELEMENTS", "FEATURE_DIM", "degrade", "featurize"]
