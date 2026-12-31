"""Tests for the hand-built models in `src/nmr/models/library/`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.data.schema import Peak, Spectrum
from nmr.models.library.tokenizer import (
    SmilesVocab, double_bond_equivalents, heavy_atom_budget, parse_formula,
    token_element, tokenize,
)

torch = pytest.importorskip("torch")


def _spectrum(formula="C7H8O", peaks=((7.2, 5, "m"), (4.6, 2, "s"), (2.1, 1, "s"))):
    return Spectrum(
        peaks=tuple(Peak(shift=s, n_h=n, multiplicity=m, j_values=(7.5,))
                    for s, n, m in peaks),
        molecular_formula=formula,
        field_mhz=400.0,
    )


# --- tokenizer ---------------------------------------------------------

def test_tokenize_keeps_two_letter_symbols_whole():
    assert tokenize("ClCBr") == ["Cl", "C", "Br"]
    assert tokenize("c1cc[nH]c1") == ["c", "1", "c", "c", "[nH]", "c", "1"]


def test_tokenize_round_trip():
    for smiles in ("CC(=O)Oc1ccccc1C(=O)O", "C[C@H](N)C(=O)O", "[Na+].[Cl-]",
                   "C1CC2CCC1C2", "Brc1ccc2[nH]ccc2c1"):
        assert "".join(tokenize(smiles)) == smiles


@pytest.mark.parametrize("token,element", [
    ("C", "C"), ("c", "C"), ("Cl", "Cl"), ("[nH]", "N"), ("[O-]", "O"),
    ("[13C]", "C"), ("(", None), ("=", None), ("1", None), ("[Se]", "Se"),
])
def test_token_element(token, element):
    assert token_element(token) == element


def test_formula_arithmetic():
    assert parse_formula("C7H6O2") == {"C": 7, "H": 6, "O": 2}
    assert dict(heavy_atom_budget("C7H6O2")) == {"C": 7, "O": 2}
    # benzoic acid: four degrees of unsaturation (ring + three double bonds)
    assert double_bond_equivalents("C7H6O2") == 5.0
    assert double_bond_equivalents("C6H12") == 1.0


def test_vocab_round_trip():
    vocab = SmilesVocab.from_smiles(["CCO", "c1ccccc1", "CC(=O)O"])
    ids = vocab.encode("CCO")
    assert ids[0] == vocab.bos and ids[-1] == vocab.eos
    assert vocab.decode(ids[1:]) == "CCO"
    assert SmilesVocab.from_dict(vocab.as_dict()).itos == vocab.itos


# --- features ----------------------------------------------------------

def test_featurize_shape_and_tokens():
    from nmr.models.library.features import FEATURE_DIM, featurize

    spectrum = _spectrum()
    features = featurize(spectrum)
    # one global token + one per element (C, O) + one per peak
    assert features.shape == (1 + 2 + 3, FEATURE_DIM)
    assert features[0, 0] == 1.0      # global
    assert features[1, 1] == 1.0      # formula
    assert features[3, 2] == 1.0      # peak


def test_degrade_removes_what_the_real_half_lacks():
    import random

    from nmr.models.library.features import degrade

    spectrum = _spectrum()
    out = degrade(spectrum, random.Random(0), drop_j=1.0, drop_nh=1.0,
                  merge=0.0, jitter=0.0)
    assert all(p.n_h is None for p in out.peaks)
    assert all(not p.j_values and p.multiplicity is None for p in out.peaks)
    assert out.molecular_formula == spectrum.molecular_formula


# --- the constraint ----------------------------------------------------

def _tiny_model(vocab):
    from nmr.models.library.peakformer import PeakFormer, PeakFormerConfig

    cfg = PeakFormerConfig(d_model=32, n_heads=2, n_encoder_layers=1,
                           n_decoder_layers=1, d_ff=32, dropout=0.0,
                           max_len=64, vocab_size=len(vocab))
    net = PeakFormer(cfg)
    net.eval()
    return net


def test_beam_cannot_leave_the_formula():
    """Whatever an untrained network prefers, no finished beam may spend more
    heavy atoms than the formula allows."""
    from nmr.models.library.features import featurize
    from nmr.models.library.peakformer import constrained_beam

    torch.manual_seed(0)
    vocab = SmilesVocab.from_smiles(
        ["CCO", "c1ccccc1", "CC(=O)O", "CC(C)=O", "OCC", "c1ccncc1"])
    net = _tiny_model(vocab)
    spectrum = _spectrum("C3H8O")
    budget = heavy_atom_budget(spectrum.molecular_formula)
    finished = constrained_beam(net, vocab, featurize(spectrum), budget,
                                beam_size=8, max_len=40)
    assert finished, "the beam should finish at least once"
    for smiles, _ in finished:
        counts = {}
        for token in tokenize(smiles):
            element = token_element(token)
            if element and element != "H":
                counts[element] = counts.get(element, 0) + 1
        assert counts == dict(budget), smiles


def test_model_returns_nothing_without_a_formula():
    from nmr.models.library.peakformer import PeakFormerModel

    # A missing formula is answered before the checkpoint is even opened.
    model = PeakFormerModel(checkpoint_path="does-not-exist.pt")
    assert model.predict(_spectrum(formula=None)) == []


# --- re-ranking --------------------------------------------------------

def test_region_counts():
    from nmr.models.library.rerank import proton_regions

    # toluene: five aromatic H, three aliphatic
    assert proton_regions("Cc1ccccc1") == (5, 0, 3)
    # benzaldehyde: the formyl proton counts with the aromatics
    assert proton_regions("O=Cc1ccccc1") == (6, 0, 0)
    # the OH of ethanol is left out of all three
    assert proton_regions("CCO") == (0, 0, 5)


def test_region_penalty_prefers_the_right_ring_count():
    from nmr.models.library.rerank import region_penalty, rescore

    spectrum = Spectrum(
        peaks=(Peak(shift=7.25, n_h=5.0, multiplicity="m"),
               Peak(shift=2.34, n_h=3.0, multiplicity="s")),
        molecular_formula="C7H8",
    )
    assert region_penalty("Cc1ccccc1", spectrum) == 0.0
    # cycloheptatriene is the same formula with no aromatic ring at all
    assert region_penalty("C1=CC=CC=C1C", spectrum) == 0.0  # Kekule toluene
    assert region_penalty("C1C=CC=CC=C1", spectrum) > 0.0
    ranked = rescore([("C1=CC2CC2C=C1", -1.0), ("Cc1ccccc1", -2.0)], spectrum)
    assert ranked[0][0] == "Cc1ccccc1"


def test_environment_count():
    from nmr.models.library.rerank import environment_count

    assert environment_count("CC") == 1        # six equivalent protons
    assert environment_count("Cc1ccccc1") == 4  # methyl + ortho/meta/para


def test_decoder_reads_the_spectrum():
    """The decoder's own output must depend on the peaks it was given.

    This is the regression test for an inverted attention mask: a boolean
    `attn_mask` in torch means "True = take part in attention", so passing the
    padding mask negated masks out every real token. Nothing fails loudly —
    the loss still falls, because the decoder learns the SMILES language on
    its own — and the model simply stops being a spectrum model.
    """
    from nmr.models.library.features import featurize
    from nmr.models.library.peakformer import PeakFormer, PeakFormerConfig

    torch.manual_seed(0)
    vocab = SmilesVocab.from_smiles(["CCO", "c1ccccc1", "CC(=O)O"])
    cfg = PeakFormerConfig(d_model=32, n_heads=2, n_encoder_layers=2,
                           n_decoder_layers=2, d_ff=32, dropout=0.0,
                           max_len=32, vocab_size=len(vocab))
    net = PeakFormer(cfg)
    net.eval()
    prefix = torch.tensor([[vocab.bos, vocab.stoi["C"]]])

    def logits_for(spectrum):
        features = torch.from_numpy(featurize(spectrum))[None]
        mask = torch.ones(1, features.shape[1], dtype=torch.bool)
        with torch.no_grad():
            return net(features, mask, prefix)

    aromatic = _spectrum("C7H8O", peaks=((7.3, 5, "m"), (4.6, 2, "s"),
                                         (2.4, 1, "s")))
    aliphatic = _spectrum("C7H8O", peaks=((1.3, 5, "m"), (0.9, 2, "t"),
                                          (0.8, 1, "d")))
    difference = (logits_for(aromatic) - logits_for(aliphatic)).abs().max()
    assert float(difference) > 1e-4, "the decoder is ignoring the encoder"
