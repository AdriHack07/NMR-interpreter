#!/usr/bin/env python3
"""Train PeakFormer on the training spectra and write a checkpoint.

    python scripts/train_peakformer.py --epochs 6 --out results/peakformer.pt

Training is deliberately separate from `run_eval.py`: the checkpoint is the
expensive thing, and scoring it should be repeatable without paying for the
training again. The frozen test set is never opened here.

Two augmentations, both on by default, both aimed at a measured weakness:

  * **randomised SMILES** — the same molecule written from a different
    starting atom each epoch, so the decoder learns the molecule rather than
    RDKit's canonical traversal order;
  * **degraded spectra** — integration, multiplicity and coupling constants
    thrown away at random, and lines merged by environment, so the model is
    forced to work on the kind of peak list the real half of the test set
    actually carries (`--no-degrade` switches it off).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.data.schema import load_records  # noqa: E402
from nmr.models.library.features import degrade, featurize  # noqa: E402
from nmr.models.library.peakformer import (  # noqa: E402
    PeakFormer, PeakFormerConfig,
)
from nmr.models.library.tokenizer import SmilesVocab, tokenize  # noqa: E402


class SpectraDataset(Dataset):
    def __init__(self, records, vocab: SmilesVocab, max_len: int,
                 augment: bool, degrade_on: bool, seed: int = 0):
        self.records = records
        self.vocab = vocab
        self.max_len = max_len
        self.augment = augment
        self.degrade_on = degrade_on
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        rng = random.Random((self.seed, self.epoch, index).__hash__())
        smiles = record.smiles
        if self.augment:
            smiles = _randomise(smiles, rng) or record.smiles
        ids = self.vocab.encode(smiles)[: self.max_len]
        spectrum = record.spectrum
        if self.degrade_on:
            spectrum = degrade(spectrum, rng, drop_j=0.35, drop_nh=0.3,
                               merge=0.25, jitter=0.01)
        features = featurize(spectrum)
        return features, np.array(ids, dtype=np.int64)


def _randomise(smiles: str, rng: random.Random) -> str | None:
    from rdkit import Chem

    if rng.random() < 0.35:
        return smiles  # keep the canonical form some of the time
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=False, doRandom=True)
    except Exception:
        return None


def collate(batch, pad: int):
    max_feat = max(f.shape[0] for f, _ in batch)
    max_tok = max(len(t) for _, t in batch)
    n = len(batch)
    features = np.zeros((n, max_feat, batch[0][0].shape[1]), dtype=np.float32)
    mask = np.zeros((n, max_feat), dtype=bool)
    tokens = np.full((n, max_tok), pad, dtype=np.int64)
    for i, (f, t) in enumerate(batch):
        features[i, : f.shape[0]] = f
        mask[i, : f.shape[0]] = True
        tokens[i, : len(t)] = t
    return (torch.from_numpy(features), torch.from_numpy(mask),
            torch.from_numpy(tokens))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/proc/train_experimental.parquet")
    parser.add_argument("--val", default="data/proc/val_experimental.parquet")
    parser.add_argument("--out", default="results/peakformer.pt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=768)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--max-tokens", type=int, default=120,
                        help="skip molecules whose SMILES is longer than this")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--val-batches", type=int, default=40)
    parser.add_argument("--save-every", type=int, default=600,
                        help="checkpoint every N optimiser steps")
    parser.add_argument("--time-budget", type=float, default=0.0,
                        help="stop after this many seconds (0 = no limit)")
    parser.add_argument("--degrade", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--resume", default="")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    torch.manual_seed(7)

    train_path = ROOT / args.train
    val_path = ROOT / args.val
    print(f"loading {train_path}", flush=True)
    train_records = load_records(train_path)
    val_records = load_records(val_path)
    if args.limit:
        train_records = train_records[: args.limit]

    kept = [r for r in train_records if len(tokenize(r.smiles)) <= args.max_tokens]
    print(f"{len(kept)} of {len(train_records)} training spectra kept "
          f"(SMILES <= {args.max_tokens} tokens)", flush=True)
    vocab = SmilesVocab.from_smiles((r.smiles for r in kept), min_count=2)
    print(f"vocabulary: {len(vocab)} tokens", flush=True)

    cfg = PeakFormerConfig(
        d_model=args.d_model, n_heads=args.heads, n_encoder_layers=args.layers,
        n_decoder_layers=args.layers, d_ff=args.d_ff, dropout=args.dropout,
        max_len=args.max_len, vocab_size=len(vocab),
    )
    net = PeakFormer(cfg)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"{n_params/1e6:.2f}M parameters", flush=True)

    start_epoch = 0
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        vocab = SmilesVocab.from_dict(payload["vocab"])
        net.load_state_dict(payload["state_dict"])
        start_epoch = int(payload.get("epoch", 0))
        print(f"resumed from {args.resume} at epoch {start_epoch}", flush=True)

    train_set = SpectraDataset(kept, vocab, args.max_len, args.augment,
                               args.degrade)
    val_set = SpectraDataset(val_records, vocab, args.max_len, False, False)
    pad = vocab.pad

    optimiser = torch.optim.AdamW(net.parameters(), lr=args.lr,
                                 weight_decay=0.01, betas=(0.9, 0.98))
    steps_per_epoch = math.ceil(len(train_set) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup = min(1000, total_steps // 20 or 1)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".log.jsonl")

    def save(epoch: int, step: int, val_loss: float | None) -> None:
        torch.save({
            "state_dict": net.state_dict(),
            "vocab": vocab.as_dict(),
            "config": cfg.__dict__,
            "epoch": epoch,
            "step": step,
            "val_loss": val_loss,
            "args": vars(args),
        }, out_path)

    started = time.time()
    step = 0
    best_val = float("inf")
    for epoch in range(start_epoch, args.epochs):
        train_set.epoch = epoch
        loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, collate_fn=lambda b: collate(b, pad),
            drop_last=True, persistent_workers=False,
        )
        net.train()
        running = 0.0
        seen = 0
        epoch_started = time.time()
        for features, mask, tokens in loader:
            step += 1
            for group in optimiser.param_groups:
                group["lr"] = lr_at(step)
            logits = net(features, mask, tokens[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tokens[:, 1:].reshape(-1), ignore_index=pad,
            )
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            running += float(loss.detach())
            seen += 1
            if step % 50 == 0:
                rate = seen * args.batch_size / (time.time() - epoch_started)
                print(f"epoch {epoch} step {step}/{total_steps} "
                      f"loss {running/seen:.4f} {rate:.0f} spectra/s "
                      f"{(time.time()-started)/60:.1f} min", flush=True)
            if step % args.save_every == 0:
                save(epoch, step, None)
            if args.time_budget and time.time() - started > args.time_budget:
                print("time budget reached", flush=True)
                break
        val_loss = evaluate_loss(net, val_set, pad, args)
        print(f"epoch {epoch} done: train {running/max(seen,1):.4f} "
              f"val {val_loss:.4f} ({(time.time()-started)/60:.1f} min)", flush=True)
        with log_path.open("a") as handle:
            handle.write(json.dumps({"epoch": epoch, "step": step,
                                     "train_loss": running / max(seen, 1),
                                     "val_loss": val_loss,
                                     "minutes": (time.time() - started) / 60}) + "\n")
        save(epoch + 1, step, val_loss)
        best_val = min(best_val, val_loss)
        if args.time_budget and time.time() - started > args.time_budget:
            break
    print(f"wrote {out_path} (best val loss {best_val:.4f})", flush=True)
    return 0


@torch.no_grad()
def evaluate_loss(net, val_set, pad, args) -> float:
    net.eval()
    loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=lambda b: collate(b, pad))
    total, batches = 0.0, 0
    for features, mask, tokens in loader:
        logits = net(features, mask, tokens[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               tokens[:, 1:].reshape(-1), ignore_index=pad)
        total += float(loss)
        batches += 1
        if batches >= args.val_batches:
            break
    net.train()
    return total / max(batches, 1)


if __name__ == "__main__":
    sys.exit(main())
