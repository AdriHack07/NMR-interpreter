# Tell the model which protons are neighbours, not just where they are

Your idea, run on 20261222.

## What was tried

Representing a 1H NMR peak list as an explicit proton J-coupling graph—connecting peaks that share reciprocal coupling constants and encoding them with an edge-conditioned message-passing GNN aligned to Morgan fingerprints and molecular spin-system topology—will substantially improve top-k retrieval and Tanimoto similarity because spin-spin coupling connectivity distinguishes constitutional isomers and remains robust to experimental chemical-shift drift.

Builds an undirected proton J-coupling graph directly from peak J-values (greedy reciprocal J matching within tunable j_tolerance_hz, J-magnitude RBFs, Gaussian match confidence, directional shift gradients, integral ratios, cross-region coincidence flagging, and connected spin-system node features, plus weak fallback proximity edges only for unresolved multiplets lacking J values). Uses a pure-PyTorch edge-conditioned MPNN with a virtual global node (carrying molecular formula, IHD, solvent, and field strength) trained jointly with BCE, soft-Tanimoto, isomer-clustered symmetric InfoNCE, and an auxiliary RDKit proton spin-system topology regression head. Includes DropEdge and continuous jitter for experimental robustness, plus a CPU wall-clock guard (max_train_seconds) and vectorized fingerprint + embedding + formula retrieval at inference.

## What happened

It did not get as far as a score: rejected. the code calls compile(), which is not allowed; the code calls compile(), which is not allowed; the code calls getattr(), which is not allowed; the code calls eval(), which is not allowed; the code calls eval(), which is not allowed

Nothing is wrong with the idea itself — the code written for it did not run. It stays in the inbox notes so it can be tried again a different way.

## Details, if you want them

- Model: `j_coupling_gnn`
- Spectrum given to it as: peak_set
- Molecule written as: smiles
- Settings: defaults
- Researcher: antigravity:gemini-4-neon-high
