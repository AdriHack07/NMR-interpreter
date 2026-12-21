"""Output representations: the ways a molecule can be written for a model to
predict. Each one encodes a SMILES string and decodes back to SMILES, so the
harness always scores plain SMILES whatever the model generates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from ..chem.checkers import canonical_smiles


@dataclass(frozen=True)
class OutputRepresentation:
    name: str
    encode: Callable[[str], str | None]
    decode: Callable[[str], str | None]
    description: str = ""


OUTPUT_REPRESENTATIONS: dict[str, OutputRepresentation] = {}


def register_output(name: str, description: str = ""):
    def wrap(pair):
        encode, decode = pair
        OUTPUT_REPRESENTATIONS[name] = OutputRepresentation(
            name, encode, decode, description
        )
        return pair

    return wrap


def get_output(name: str) -> OutputRepresentation:
    try:
        return OUTPUT_REPRESENTATIONS[name]
    except KeyError:
        raise KeyError(
            f"unknown output representation {name!r}; have "
            f"{sorted(OUTPUT_REPRESENTATIONS)}"
        ) from None


# --------------------------------------------------------------------------
# O1 — canonical SMILES
# --------------------------------------------------------------------------

register_output("smiles", "Canonical SMILES, as RDKit writes it.")(
    (canonical_smiles, canonical_smiles)
)


# --------------------------------------------------------------------------
# O2 — SELFIES (every string decodes to a valid molecule)
# --------------------------------------------------------------------------

def _selfies_encode(smiles: str) -> str | None:
    import selfies

    canonical = canonical_smiles(smiles)
    if canonical is None:
        return None
    try:
        return selfies.encoder(canonical)
    except Exception:
        return None


def _selfies_decode(text: str) -> str | None:
    import selfies

    try:
        return canonical_smiles(selfies.decoder(text))
    except Exception:
        return None


register_output("selfies", "SELFIES: any syntactically correct string is a "
                           "valid molecule.")((_selfies_encode, _selfies_decode))


# --------------------------------------------------------------------------
# O3 — atom-count-aware SMILES, kept for agents to extend (SAFE, graphs, ...)
# --------------------------------------------------------------------------

def _formula_tagged_encode(smiles: str) -> str | None:
    from ..chem.checkers import molecular_formula

    canonical = canonical_smiles(smiles)
    if canonical is None:
        return None
    formula = molecular_formula(canonical)
    return f"{formula}|{canonical}" if formula else canonical


def _formula_tagged_decode(text: str) -> str | None:
    return canonical_smiles(text.split("|")[-1].strip())


register_output(
    "formula_tagged_smiles",
    "SMILES prefixed with the molecular formula, so a decoder can be "
    "constrained to a formula while generating.",
)((_formula_tagged_encode, _formula_tagged_decode))


def available_outputs() -> Iterable[str]:
    return sorted(OUTPUT_REPRESENTATIONS)


__all__ = [
    "OUTPUT_REPRESENTATIONS",
    "OutputRepresentation",
    "available_outputs",
    "get_output",
    "register_output",
]
