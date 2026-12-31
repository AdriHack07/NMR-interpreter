"""PeakFormer: a formula-constrained spectrum-to-SMILES transformer.

The hypothesis, in one sentence: a sequence model that writes the structure
one atom at a time, and is physically unable to write a structure whose
formula is wrong, should beat an elucidator that assembles fragments, because
the molecular formula removes most of the search space for free.

Three parts:

  * a set-transformer encoder over the tokens `features.featurize` builds
    (global, one per element of the formula, one per signal);
  * a causal transformer decoder over SMILES tokens, with a key/value cache so
    that beam search costs one small forward per step rather than one per
    prefix;
  * a beam search that carries an **atom budget**. Every token that would
    spend a heavy atom the formula does not have left is masked out, and the
    end-of-sequence token is masked until the budget is exactly spent and
    every ring and branch is closed. A beam therefore cannot finish on a
    molecule with the wrong formula, which is what the scorer deletes first.

Trained weights are not in the repository: `scripts/train_peakformer.py`
writes a checkpoint and the model class loads it from `checkpoint_path`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...data.schema import Record, Spectrum
from ...registry import register_model
from ..base import BaseModel, Candidate
from .features import FEATURE_DIM, featurize
from .rerank import rescore
from .tokenizer import SmilesVocab, heavy_atom_budget


# --------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------

@dataclass
class PeakFormerConfig:
    d_model: int = 256
    n_heads: int = 4
    n_encoder_layers: int = 4
    n_decoder_layers: int = 4
    d_ff: int = 768
    dropout: float = 0.1
    max_len: int = 160
    vocab_size: int = 0


class _SelfAttention(nn.Module):
    """Multi-head self-attention with an optional key/value cache."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x, causal: bool, cache: dict | None = None,
                key_padding_mask: torch.Tensor | None = None):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
            causal = False  # one query attending to the whole cached prefix
        attn_mask = None
        if key_padding_mask is not None:
            # torch's boolean attn_mask is "True = take part in attention", so
            # the padding mask goes in as it is. Inverting it here silently
            # masks out every real token and leaves the decoder reading
            # nothing at all, which costs no error and no NaN -- only a model
            # that ignores its input. `test_decoder_reads_the_spectrum` is the
            # guard against it coming back.
            attn_mask = key_padding_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).reshape(b, t, -1)
        return self.out(y)


class _CrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x, memory, memory_mask, cache: dict | None = None):
        b, t, _ = x.shape
        q = self.q(x).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        if cache is not None and "k" in cache:
            k, v = cache["k"], cache["v"]
        else:
            k, v = self.kv(memory).chunk(2, dim=-1)
            s = memory.shape[1]
            k = k.view(b, s, self.n_heads, self.d_head).transpose(1, 2)
            v = v.view(b, s, self.n_heads, self.d_head).transpose(1, 2)
            if cache is not None:
                cache["k"], cache["v"] = k, v
        attn_mask = None
        if memory_mask is not None:
            attn_mask = memory_mask[:, None, None, :]  # True = attend
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).reshape(b, t, -1)
        return self.out(y)


def _ff(d_model: int, d_ff: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(d_ff, d_model),
    )


class _EncoderLayer(nn.Module):
    def __init__(self, cfg: PeakFormerConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = _SelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ff = _ff(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, mask):
        x = x + self.drop(self.attn(self.norm1(x), causal=False,
                                    key_padding_mask=mask))
        return x + self.drop(self.ff(self.norm2(x)))


class _DecoderLayer(nn.Module):
    def __init__(self, cfg: PeakFormerConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.self_attn = _SelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.cross_attn = _CrossAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm3 = nn.LayerNorm(cfg.d_model)
        self.ff = _ff(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, memory, memory_mask, cache: dict | None = None):
        self_cache = None if cache is None else cache.setdefault("self", {})
        cross_cache = None if cache is None else cache.setdefault("cross", {})
        x = x + self.drop(self.self_attn(self.norm1(x), causal=cache is None,
                                        cache=self_cache))
        x = x + self.drop(self.cross_attn(self.norm2(x), memory, memory_mask,
                                          cache=cross_cache))
        return x + self.drop(self.ff(self.norm3(x)))


class PeakFormer(nn.Module):
    def __init__(self, cfg: PeakFormerConfig):
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Sequential(
            nn.Linear(FEATURE_DIM, cfg.d_model), nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.encoder = nn.ModuleList(_EncoderLayer(cfg)
                                     for _ in range(cfg.n_encoder_layers))
        self.encoder_norm = nn.LayerNorm(cfg.d_model)
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.decoder = nn.ModuleList(_DecoderLayer(cfg)
                                     for _ in range(cfg.n_decoder_layers))
        self.decoder_norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.head.weight = self.token_emb.weight  # tied
        self.drop = nn.Dropout(cfg.dropout)
        # Tied embeddings with the default N(0, 1) init make the first logits
        # proportional to d_model, so training starts from a loss of ~20
        # instead of ln(vocab). Scale them down.
        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def encode(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(features)
        for layer in self.encoder:
            x = layer(x, mask)
        return self.encoder_norm(x)

    def decode(self, tokens: torch.Tensor, memory: torch.Tensor,
               memory_mask: torch.Tensor, caches: list[dict] | None = None,
               offset: int = 0) -> torch.Tensor:
        positions = torch.arange(offset, offset + tokens.shape[1],
                                 device=tokens.device)
        x = self.drop(self.token_emb(tokens) + self.pos_emb(positions)[None])
        for i, layer in enumerate(self.decoder):
            cache = None if caches is None else caches[i]
            x = layer(x, memory, memory_mask, cache=cache)
        return self.head(self.decoder_norm(x))

    def forward(self, features, feature_mask, tokens_in):
        memory = self.encode(features, feature_mask)
        return self.decode(tokens_in, memory, feature_mask)

    def new_caches(self) -> list[dict]:
        return [{} for _ in self.decoder]


# --------------------------------------------------------------------------
# constrained beam search
# --------------------------------------------------------------------------

_OPEN, _CLOSE = "(", ")"
_BONDS = frozenset(("=", "#", "-", "/", "\\", ":", "~", "$"))
#: Deeper branch nesting than this does not occur in the training
#: SMILES and only wastes beam slots.
_MAX_DEPTH = 5


class _BeamState:
    __slots__ = ("tokens", "logprob", "spent", "depth", "rings", "done")

    def __init__(self, tokens, logprob, spent, depth, rings, done=False):
        self.tokens = tokens
        self.logprob = logprob
        self.spent = spent
        self.depth = depth
        self.rings = rings
        self.done = done


def _ring_label(token: str) -> str | None:
    if token.isdigit():
        return token
    if token.startswith("%"):
        return token
    return None


@torch.no_grad()
def constrained_beam(
    model: PeakFormer,
    vocab: SmilesVocab,
    features: np.ndarray,
    budget: dict,
    beam_size: int = 24,
    max_len: int = 150,
    length_penalty: float = 0.0,
) -> list[tuple[str, float]]:
    """Beam search that cannot spend more atoms than the formula allows.

    Returns `(smiles, logprob)` for every finished beam, best first.
    """
    device = next(model.parameters()).device
    feats = torch.from_numpy(features)[None].to(device)
    mask = torch.ones(1, feats.shape[1], dtype=torch.bool, device=device)
    memory = model.encode(feats, mask)

    budget = {k: int(v) for k, v in budget.items()}
    total_budget = sum(budget.values())
    beams = [_BeamState([vocab.bos], 0.0, {}, 0, set())]
    caches = model.new_caches()
    memory_b = memory
    mask_b = mask
    finished: list[tuple[str, float]] = []

    element_of = vocab.element_of
    itos = vocab.itos

    for step in range(max_len):
        live = [b for b in beams if not b.done]
        if not live:
            break
        n = len(live)
        if memory_b.shape[0] != n:
            memory_b = memory.expand(n, -1, -1).contiguous()
            mask_b = mask.expand(n, -1).contiguous()
        last = torch.tensor([[b.tokens[-1]] for b in live], device=device)
        if step == 0:
            caches = model.new_caches()
            logits = model.decode(last, memory_b, mask_b, caches=caches, offset=0)
        else:
            logits = model.decode(last, memory_b, mask_b, caches=caches,
                                  offset=step)
        logits = logits[:, -1, :].float()

        # --- the constraint ------------------------------------------
        banned = torch.zeros_like(logits, dtype=torch.bool)
        for i, beam in enumerate(live):
            spent_total = sum(beam.spent.values())
            for token_id, element in enumerate(element_of):
                if not element:
                    continue
                if beam.spent.get(element, 0) + 1 > budget.get(element, 0):
                    banned[i, token_id] = True
            # structural rules: things that can never parse, so a beam slot
            # spent on them is a slot wasted.
            previous = itos[beam.tokens[-1]] if beam.tokens else ""
            after_bond = previous in _BONDS
            after_open = previous == _OPEN
            remaining = total_budget - spent_total
            for token_id, token in enumerate(itos):
                label = _ring_label(token)
                if token == _CLOSE and (beam.depth == 0 or after_open
                                        or after_bond):
                    banned[i, token_id] = True
                elif token in _BONDS and (after_bond or after_open):
                    banned[i, token_id] = True
                elif token == _OPEN and (after_open or after_bond
                                         or remaining < 2
                                         or beam.depth >= _MAX_DEPTH):
                    # A branch needs an atom inside it and an atom after it,
                    # so opening one with fewer than two atoms left in the
                    # formula is a beam slot thrown away.
                    banned[i, token_id] = True
                elif label is not None and (after_open or len(beam.tokens) == 1
                                            or (label not in beam.rings
                                                and remaining < 2)):
                    banned[i, token_id] = True
            complete = spent_total == total_budget and beam.depth == 0 and not beam.rings
            if not complete:
                banned[i, vocab.eos] = True
            banned[i, vocab.pad] = True
            banned[i, vocab.bos] = True
            banned[i, vocab.unk] = True
        logits = logits.masked_fill(banned, float("-inf"))
        logprobs = torch.log_softmax(logits, dim=-1)

        k = min(beam_size, logprobs.shape[-1])
        top_lp, top_ix = logprobs.topk(k, dim=-1)
        candidates: list[tuple[float, int, int]] = []
        for i in range(n):
            for j in range(k):
                lp = float(top_lp[i, j])
                if lp == float("-inf") or math.isnan(lp):
                    continue
                candidates.append((live[i].logprob + lp, i, int(top_ix[i, j])))
        if not candidates:
            break
        candidates.sort(key=lambda c: -c[0])

        next_beams: list[_BeamState] = []
        order: list[int] = []
        for score, i, token_id in candidates:
            parent = live[i]
            token = itos[token_id]
            if token_id == vocab.eos:
                # A finished sequence is always collected. Capping it with the
                # beam width lets a full slate of half-written continuations
                # crowd out the one beam that actually completed the formula,
                # which is how a search over a small vocabulary ends up
                # returning nothing at all.
                finished.append((vocab.decode(parent.tokens[1:]), score))
                continue
            if len(next_beams) >= beam_size:
                continue
            spent = dict(parent.spent)
            element = element_of[token_id]
            if element:
                spent[element] = spent.get(element, 0) + 1
            depth = parent.depth + (1 if token == _OPEN else -1 if token == _CLOSE else 0)
            rings = set(parent.rings)
            label = _ring_label(token)
            if label is not None:
                rings.symmetric_difference_update({label})
            next_beams.append(_BeamState(parent.tokens + [token_id], score,
                                         spent, depth, rings))
            order.append(i)
        if not next_beams:
            break
        if len(finished) >= beam_size * 2:
            break
        # reorder the caches to follow the surviving beams
        index = torch.tensor(order, device=device)
        for cache in caches:
            for part in ("self", "cross"):
                sub = cache.get(part)
                if sub and "k" in sub:
                    sub["k"] = sub["k"].index_select(0, index)
                    sub["v"] = sub["v"].index_select(0, index)
        beams = next_beams

    if length_penalty:
        finished = [(s, lp / (len(s) ** length_penalty or 1.0)) for s, lp in finished]
    finished.sort(key=lambda item: -item[1])
    return finished


# --------------------------------------------------------------------------
# the model, as the harness sees it
# --------------------------------------------------------------------------

@register_model("peakformer_formula_decoder")
class PeakFormerModel(BaseModel):
    """Spectrum -> SMILES, one atom at a time, inside the formula."""

    input_representation = "peak_set"
    output_representation = "smiles_formula_masked"
    family = "seq2seq_constrained"

    SEARCH_SPACE = {
        "beam_size": ("int", 8, 48),
        "temperature": ("log_float", 0.2, 3.0),
        "length_penalty": ("categorical", [0.0, 0.3, 0.6]),
        "region_weight": ("categorical", [0.0, 1.0, 2.0, 4.0]),
        "environment_weight": ("categorical", [0.0, 0.25, 0.5, 1.0]),
    }

    def __init__(self, checkpoint_path: str = "results/peakformer.pt",
                 beam_size: int = 24, temperature: float = 1.0,
                 length_penalty: float = 0.0, confidence: float = 0.9,
                 pool: int = 20, retry_beam_size: int = 64,
                 region_weight: float = 2.0,
                 environment_weight: float = 0.5, device: str = "cpu"):
        self.checkpoint_path = checkpoint_path
        self.beam_size = int(beam_size)
        self.temperature = float(temperature)
        self.length_penalty = float(length_penalty)
        self.confidence = float(confidence)
        self.pool = int(pool)
        self.retry_beam_size = int(retry_beam_size)
        self.region_weight = float(region_weight)
        self.environment_weight = float(environment_weight)
        self.device = device
        self.net: PeakFormer | None = None
        self.vocab: SmilesVocab | None = None

    # The weights come from scripts/train_peakformer.py; `fit` only loads
    # them, so that scoring a trained checkpoint costs nothing.
    def fit(self, records: Iterable[Record]) -> "PeakFormerModel":
        self.load()
        return self

    def load(self) -> "PeakFormerModel":
        if self.net is not None:
            return self
        payload = torch.load(self.checkpoint_path, map_location="cpu",
                             weights_only=False)
        self.vocab = SmilesVocab.from_dict(payload["vocab"])
        cfg = PeakFormerConfig(**payload["config"])
        net = PeakFormer(cfg)
        net.load_state_dict(payload["state_dict"])
        net.eval()
        self.net = net.to(self.device)
        return self

    def predict(self, spectrum: Spectrum, top_k: int = 5) -> Sequence[Candidate]:
        from ...chem import sanity
        from ...chem.checkers import canonical_smiles, formula_matches

        budget = heavy_atom_budget(spectrum.molecular_formula)
        if not budget:
            return []
        self.load()
        assert self.net is not None and self.vocab is not None
        features = featurize(spectrum)

        def search(width: int) -> list[tuple[str, float]]:
            finished = constrained_beam(
                self.net, self.vocab, features, budget, beam_size=width,
                length_penalty=self.length_penalty,
            )
            kept: list[tuple[str, float]] = []
            seen: set[str] = set()
            for smiles, logprob in finished:
                canonical = canonical_smiles(smiles)
                if not canonical or canonical in seen:
                    continue
                if not formula_matches(canonical, spectrum.molecular_formula):
                    continue
                if not sanity.is_sane(canonical, spectrum):
                    continue
                seen.add(canonical)
                kept.append((canonical, logprob))
                if len(kept) >= max(self.pool, top_k):
                    break
            return kept

        kept = search(self.beam_size)
        if not kept and self.retry_beam_size > self.beam_size:
            # Coverage is worth more than speed: a spectrum answered with
            # nothing scores zero however good the five would have been, and
            # a wider beam is only paid for on the spectra that needed it.
            kept = search(self.retry_beam_size)
        if not kept:
            return []
        if self.region_weight or self.environment_weight:
            kept = rescore(kept, spectrum, region_weight=self.region_weight,
                           environment_weight=self.environment_weight)
        kept = kept[:top_k]
        scores = np.array([lp for _, lp in kept], dtype=np.float64)
        scores = scores / max(self.temperature, 1e-3)
        scores -= scores.max()
        weights = np.exp(scores)
        weights /= weights.sum()
        return [Candidate(smiles=s, probability=float(w) * self.confidence)
                for (s, _), w in zip(kept, weights)]


__all__ = ["PeakFormer", "PeakFormerConfig", "PeakFormerModel",
           "constrained_beam"]
