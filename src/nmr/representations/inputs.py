"""Input representations: the ways a spectrum can be shown to a model.

Every representation is registered under a short name so a model (or an agent
searching over architectures) can pick one by name, and so the harness can
report which representation each result used.

Add a new one with @register_input("name", kind=...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from ..data.schema import MULTIPLICITIES, Spectrum

# The ppm window all grid representations use.
PPM_MIN, PPM_MAX = -2.0, 14.0


@dataclass(frozen=True)
class InputRepresentation:
    name: str
    kind: str  # "text" | "vector" | "set"
    fn: Callable[[Spectrum], object]
    description: str = ""

    def __call__(self, spectrum: Spectrum):
        return self.fn(spectrum)


INPUT_REPRESENTATIONS: dict[str, InputRepresentation] = {}


def register_input(name: str, kind: str, description: str = ""):
    def wrap(fn):
        INPUT_REPRESENTATIONS[name] = InputRepresentation(name, kind, fn, description)
        return fn

    return wrap


def get_input(name: str) -> InputRepresentation:
    try:
        return INPUT_REPRESENTATIONS[name]
    except KeyError:
        raise KeyError(
            f"unknown input representation {name!r}; have "
            f"{sorted(INPUT_REPRESENTATIONS)}"
        ) from None


# --------------------------------------------------------------------------
# I1 — the peak list as text, the way a chemist writes it
# --------------------------------------------------------------------------

@register_input("peak_text", kind="text",
                description="Peak list written as text, chemist style.")
def peak_text(spectrum: Spectrum) -> str:
    parts = []
    for peak in sorted(spectrum.peaks, key=lambda p: -p.shift):
        chunk = f"{peak.shift:.2f}"
        details = []
        if peak.multiplicity:
            details.append(peak.multiplicity)
        if peak.n_h:
            details.append(f"{peak.n_h:g}H")
        if peak.j_values:
            details.append("J = " + ", ".join(f"{j:.1f}" for j in peak.j_values))
        if details:
            chunk += " (" + ", ".join(details) + ")"
        parts.append(chunk)
    head = f"1H NMR [{spectrum.molecular_formula or '?'}]"
    return f"{head} δ " + ", ".join(parts)


# --------------------------------------------------------------------------
# I2 — the peak list as a set of feature vectors (for set transformers etc.)
# --------------------------------------------------------------------------

@register_input("peak_set", kind="set",
                description="One feature vector per peak: shift, nH, "
                            "multiplicity one-hot, first two J values.")
def peak_set(spectrum: Spectrum) -> np.ndarray:
    rows = []
    for peak in sorted(spectrum.peaks, key=lambda p: -p.shift):
        one_hot = [0.0] * len(MULTIPLICITIES)
        if peak.multiplicity in MULTIPLICITIES:
            one_hot[MULTIPLICITIES.index(peak.multiplicity)] = 1.0
        js = list(peak.j_values[:2]) + [0.0] * (2 - len(peak.j_values[:2]))
        rows.append([peak.shift, peak.n_h or 0.0, peak.width, *one_hot, *js])
    if not rows:
        return np.zeros((0, 5 + len(MULTIPLICITIES)), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


# --------------------------------------------------------------------------
# I3 — binned intensity vector built from the peak list
# --------------------------------------------------------------------------

def _grid(n_bins: int) -> np.ndarray:
    return np.linspace(PPM_MIN, PPM_MAX, n_bins, dtype=np.float32)


@register_input("binned_grid", kind="vector",
                description="Integration binned onto a fixed ppm grid "
                            "(default 0.02 ppm per bin).")
def binned_grid(spectrum: Spectrum, n_bins: int = 800) -> np.ndarray:
    vector = np.zeros(n_bins, dtype=np.float32)
    span = PPM_MAX - PPM_MIN
    for peak in spectrum.peaks:
        index = int((peak.shift - PPM_MIN) / span * n_bins)
        if 0 <= index < n_bins:
            vector[index] += float(peak.n_h or 1.0)
    return vector


# --------------------------------------------------------------------------
# I4 — Lorentzian line shapes on a grid (closest to a real spectrum trace)
# --------------------------------------------------------------------------

@register_input("lorentzian_grid", kind="vector",
                description="Peaks broadened into Lorentzian lines on a ppm "
                            "grid; approximates the measured trace.")
def lorentzian_grid(spectrum: Spectrum, n_bins: int = 800,
                    half_width: float = 0.01) -> np.ndarray:
    axis = _grid(n_bins)
    vector = np.zeros(n_bins, dtype=np.float32)
    for peak in spectrum.peaks:
        gamma = max(half_width, peak.width or 0.0)
        vector += float(peak.n_h or 1.0) * (gamma ** 2) / (
            (axis - peak.shift) ** 2 + gamma ** 2
        )
    return vector


# --------------------------------------------------------------------------
# I5 — the raw trace, when the dataset ships one
# --------------------------------------------------------------------------

@register_input("raw_vector", kind="vector",
                description="The dataset's own intensity vector, resampled "
                            "to n_bins. Falls back to lorentzian_grid.")
def raw_vector(spectrum: Spectrum, n_bins: int = 800) -> np.ndarray:
    raw = spectrum.raw_intensities
    if raw is None or len(raw) == 0:
        return lorentzian_grid(spectrum, n_bins=n_bins)
    raw = np.asarray(raw, dtype=np.float32)
    source = np.linspace(0.0, 1.0, len(raw), dtype=np.float32)
    target = np.linspace(0.0, 1.0, n_bins, dtype=np.float32)
    return np.interp(target, source, raw).astype(np.float32)


def available_inputs() -> Iterable[str]:
    return sorted(INPUT_REPRESENTATIONS)


__all__ = [
    "INPUT_REPRESENTATIONS",
    "InputRepresentation",
    "PPM_MAX",
    "PPM_MIN",
    "available_inputs",
    "get_input",
    "register_input",
]
