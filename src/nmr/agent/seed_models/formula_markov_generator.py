"""Write SMILES character by character with a Markov chain conditioned on the
spectrum, then keep only what parses and matches the formula.

Unlike every model before it, this one can emit a molecule nobody has seen: it
samples strings rather than choosing from a list. It is still weak — an n-gram
chain has no idea what a ring is — but it occupies the generative niche, and it
shows what the harness does with a model whose candidates are mostly rubbish:
`valid_smiles` and `formula_match` drop, and the scorer says so.

The spectrum reaches the chain through a coarse context: how many peaks sit in
the aromatic, middle and aliphatic regions. Molecules whose context matches the
query's are what the chain is trained on, so a spectrum with four aromatic
peaks tends to produce rings.
"""

from __future__ import annotations

import random
from collections import defaultdict

from nmr.chem.checkers import canonical_smiles, formula_matches, parse_formula
from nmr.models.base import BaseModel, Candidate, normalise
from nmr.registry import register_model

START = "\x02"
END = "\x03"


def _context(spectrum) -> tuple[int, int, int]:
    """Coarse description of a spectrum: peaks per region, capped."""
    aromatic = sum(1 for p in spectrum.peaks if p.shift >= 6.0)
    middle = sum(1 for p in spectrum.peaks if 3.0 <= p.shift < 6.0)
    aliphatic = sum(1 for p in spectrum.peaks if p.shift < 3.0)
    return (min(aromatic, 6), min(middle, 4), min(aliphatic, 6))


@register_model("formula_markov_generator")
class FormulaMarkovGenerator(BaseModel):
    input_representation = "peak_text"
    output_representation = "smiles"
    family = "generative_ngram"

    SEARCH_SPACE = {
        "order": ("categorical", [3, 4, 5]),
        "samples": ("int", 100, 1500),
        "temperature": ("float", 0.4, 1.4),
    }

    def __init__(self, order: int = 4, samples: int = 400,
                 temperature: float = 0.9, seed: int = 0,
                 max_length: int = 120) -> None:
        self.order = order
        self.samples = samples
        self.temperature = temperature
        self.seed = seed
        self.max_length = max_length
        # (context, prefix) -> {next character: count}
        self.transitions: dict[tuple, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.global_transitions: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.lengths: dict[tuple, list[int]] = defaultdict(list)

    def fit(self, records):
        for record in records:
            smiles = canonical_smiles(record.smiles)
            if smiles is None or len(smiles) > self.max_length:
                continue
            context = _context(record.spectrum)
            text = START * self.order + smiles + END
            for index in range(self.order, len(text)):
                prefix = text[index - self.order : index]
                character = text[index]
                self.transitions[(context, prefix)][character] += 1
                self.global_transitions[prefix][character] += 1
            self.lengths[context].append(len(smiles))
        return self

    def _next(self, context: tuple, prefix: str, rng: random.Random) -> str:
        counts = self.transitions.get((context, prefix)) or self.global_transitions.get(prefix)
        if not counts:
            return END
        characters = list(counts)
        weights = [count ** (1.0 / max(self.temperature, 1e-3)) for count in counts.values()]
        return rng.choices(characters, weights=weights, k=1)[0]

    def _sample(self, context: tuple, rng: random.Random) -> str | None:
        text = START * self.order
        while True:
            character = self._next(context, text[-self.order :], rng)
            if character == END:
                break
            text += character
            if len(text) - self.order > self.max_length:
                return None
        return text[self.order :] or None

    def predict(self, spectrum, top_k: int = 5):
        rng = random.Random(self.seed + hash(_context(spectrum)) % 10_000)
        context = _context(spectrum)
        wanted = parse_formula(spectrum.molecular_formula)

        found: dict[str, int] = {}
        for _ in range(self.samples):
            candidate = self._sample(context, rng)
            if candidate is None:
                continue
            canonical = canonical_smiles(candidate)
            if canonical is None:
                continue
            if wanted and not formula_matches(canonical, spectrum.molecular_formula):
                continue
            found[canonical] = found.get(canonical, 0) + 1
        if not found:
            return []
        total = sum(found.values())
        ranked = sorted(found.items(), key=lambda item: -item[1])[: top_k * 2]
        return normalise(
            [Candidate(smiles=s, probability=count / total) for s, count in ranked],
            top_k,
        )
