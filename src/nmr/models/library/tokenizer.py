"""SMILES tokenizer and molecular-formula arithmetic.

Two jobs, both needed by every sequence model in `library/`:

  * turn a SMILES string into tokens and back, atom-wise rather than
    character-wise, so that `Cl` and `[nH]` are each one symbol;
  * say how many heavy atoms of each element a token spends, which is what
    lets a decoder be held to the molecular formula it was given.

The formula is the one piece of the answer the task hands over for free, and
the scorer deletes any candidate whose formula is wrong, so a decoder that
cannot overspend its atom budget never wastes one of its five places.
"""

from __future__ import annotations

import re
from collections import Counter

SMILES_TOKEN = re.compile(
    r"(\[[^\]]+\]|Br|Cl|Si|Se|se|as|B|C|N|O|P|S|F|I|b|c|n|o|p|s"
    r"|%\d{2}|\d|\(|\)|=|#|@|\+|-|\\|/|:|~|\$|\.|\*)"
)

#: Element symbols we expect in a bracket atom, longest first so that "Cl"
#: wins over "C".
_ELEMENTS = (
    "Cl", "Br", "Si", "Se", "Sn", "As", "Te", "Na", "Li", "Mg", "Al", "Ca",
    "Fe", "Co", "Ni", "Cu", "Zn", "Ge", "Sb", "Pt", "Hg", "Pb", "Cr", "Mn",
    "Ti", "Zr", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Ba", "Bi", "Tl", "Re",
    "Os", "Ir", "Au", "W", "V", "K", "B", "C", "N", "O", "P", "S", "F", "I",
    "H",
)

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = (PAD, BOS, EOS, UNK)


def tokenize(smiles: str) -> list[str]:
    """Split a SMILES string into atom-wise tokens.

    Anything the regex does not recognise is dropped rather than silently
    merged into a neighbour, which would change the molecule.
    """
    return [t for t in SMILES_TOKEN.findall(smiles) if t]


def detokenize(tokens: list[str]) -> str:
    return "".join(tokens)


def token_element(token: str) -> str | None:
    """The heavy-atom element a token adds, or None if it adds no atom.

    Aromatic lower-case symbols count as their element; hydrogens inside a
    bracket are not heavy atoms and are ignored here.
    """
    if not token:
        return None
    if token[0] == "[":
        body = token[1:-1]
        body = body.lstrip("0123456789")  # isotope
        for element in _ELEMENTS:
            if body.startswith(element):
                return "H" if element == "H" else element
            lowered = element.lower()
            if len(element) <= 2 and body.startswith(lowered) and lowered != element:
                return element
        return None
    if token in ("Br", "Cl", "Si", "Se", "Sn"):
        return token
    if token in ("B", "C", "N", "O", "P", "S", "F", "I"):
        return token
    if token in ("b", "c", "n", "o", "p", "s", "se", "as"):
        return token.capitalize()
    return None


def parse_formula(formula: str | None) -> Counter:
    """`C7H6O2` -> Counter({'C': 7, 'H': 6, 'O': 2}). Charges are ignored."""
    counts: Counter = Counter()
    if not formula:
        return counts
    for element, number in re.findall(r"([A-Z][a-z]?)(\d*)", str(formula)):
        if not element:
            continue
        counts[element] += int(number) if number else 1
    return counts


def heavy_atom_budget(formula: str | None) -> Counter:
    """The formula without its hydrogens: what a SMILES string has to spend."""
    counts = parse_formula(formula)
    counts.pop("H", None)
    return Counter({k: v for k, v in counts.items() if v > 0})


def double_bond_equivalents(formula: str | None) -> float:
    """Rings plus pi bonds, from the formula alone.

    DBE = C - H/2 - X/2 + N/2 + 1. It is the single most informative number
    the formula carries: it says how much unsaturation the structure must
    account for, which is exactly what the aromatic region of the spectrum
    reports on.
    """
    counts = parse_formula(formula)
    if not counts:
        return 0.0
    halogens = sum(counts.get(x, 0) for x in ("F", "Cl", "Br", "I"))
    return (
        counts.get("C", 0)
        + counts.get("Si", 0)
        - (counts.get("H", 0) + halogens) / 2.0
        + (counts.get("N", 0) + counts.get("P", 0)) / 2.0
        + 1.0
    )


class SmilesVocab:
    """Token <-> id, built once from the training SMILES."""

    def __init__(self, tokens: list[str]):
        self.itos = list(SPECIALS) + [t for t in tokens if t not in SPECIALS]
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad, self.bos, self.eos, self.unk = (
            self.stoi[PAD], self.stoi[BOS], self.stoi[EOS], self.stoi[UNK]
        )
        # Which heavy-atom element each id spends; "" for none.
        self.element_of = [token_element(t) or "" for t in self.itos]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, smiles: str, add_special: bool = True) -> list[int]:
        ids = [self.stoi.get(t, self.unk) for t in tokenize(smiles)]
        if add_special:
            return [self.bos] + ids + [self.eos]
        return ids

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            token = self.itos[i]
            if token == EOS:
                break
            if token in SPECIALS:
                continue
            out.append(token)
        return "".join(out)

    @classmethod
    def from_smiles(cls, smiles_iter, min_count: int = 1) -> "SmilesVocab":
        counter: Counter = Counter()
        for smiles in smiles_iter:
            counter.update(tokenize(smiles))
        tokens = [t for t, c in counter.most_common() if c >= min_count]
        return cls(tokens)

    def as_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, payload: dict) -> "SmilesVocab":
        vocab = cls.__new__(cls)
        vocab.itos = list(payload["itos"])
        vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
        vocab.pad, vocab.bos, vocab.eos, vocab.unk = (
            vocab.stoi[PAD], vocab.stoi[BOS], vocab.stoi[EOS], vocab.stoi[UNK]
        )
        vocab.element_of = [token_element(t) or "" for t in vocab.itos]
        return vocab


__all__ = [
    "SmilesVocab",
    "detokenize",
    "double_bond_equivalents",
    "heavy_atom_budget",
    "parse_formula",
    "token_element",
    "tokenize",
]
