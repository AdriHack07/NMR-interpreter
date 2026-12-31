# Let it learn from its own confident answers

Your idea, run on 20261231.

## What was tried

Training skeleton-disjoint Teacher forward-GNN elucidators and self-training a Student GNN, cross-modal encoder, and dual-regime reranker on high-confidence, chemistry-consistent pseudo-labeled answers from unknown-molecule full and shift-only spectra will improve unseen-skeleton top5_2d—especially on the shift-only NMRShiftDB2 regime—without ever touching the held-out evaluation set.

Single mechanism tested: confidence-gated molecular self-training (Teacher -> strict top-5 probability, margin, forward spectral EMD, sanity, and chemistry-consistency gate -> Student trained on 100% real labeled records plus confident pseudo-labeled pairs and roughed-up shift-only copies). Target failure slice: NMRShiftDB2 shift-only gap (0.240 vs 0.562) and >16 HA novel-molecule recall via symmetry-group 1D OT/Chamfer matching and two-parent fragment crossover. Strictly stateless inference: predict() never learns from or stores evaluation spectra. Small 3-parameter SEARCH_SPACE: conf_threshold, pseudo_weight, gnn_hidden.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 8.1% of the time, and was somewhere in its five guesses 14.8% of the time.

When it was wrong, its closest guess was loosely related (0.38 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (loosely related (0.38 similarity) against not much like it (0.24 similarity)).

## Chemistry check

Every molecule it proposed was chemically possible. Nothing was thrown away.

## Details, if you want them

- Model: `self_trained_pseudo_gnn_elucidator`
- Spectrum given to it as: peak_set
- Molecule written as: smiles
- Settings: {'conf_threshold': 0.5695254015709299, 'pseudo_weight': 0.9151893663724195, 'gnn_hidden': 154}
- Researcher: antigravity:gemini-4-neon
