# Check a guess by predicting its spectrum back

Your idea, run on 20261231.

## What was tried

Training a physics-anchored per-proton-environment forward 1H NMR GNN via dual-regime 1D Wasserstein/Chamfer supervision and using its predicted spectra to back-verify and iteratively refine novel exact-formula candidates will separate near-identical constitutional isomers (regioisomers, ester/amide flips, chain-branching) in both full-spectrum NMRTrans and shift-only NMRShiftDB2 regimes.

Single mechanism tested: cycle-consistent forward 1H NMR spectrum prediction and back-verification (analysis-by-synthesis) via a physics-anchored (Shoolery/Hammett) symmetry-pooled MPNN trained on unassigned spectra with dual-regime 1D-OT (H-weighted for NMRTrans, unweighted unique-environment plus bidirectional Chamfer for shift-only NMRShiftDB2), coupled with Round-2 forward-guided regioisomer refinement. Targets near-identical constitutional isomer confusion, the NMRShiftDB2 shift-only gap (0.215 vs 0.502), and >20 HA recall via exact-formula single-bond fragment recombination.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 13.4% of the time, and was somewhere in its five guesses 23.5% of the time.

When it was wrong, its closest guess was loosely related (0.47 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (loosely related (0.47 similarity) against not much like it (0.24 similarity)).

## Chemistry check

Every molecule it proposed was chemically possible. Nothing was thrown away.

## Details, if you want them

- Model: `forward_verified_cycle_gnn_elucidator`
- Spectrum given to it as: peak_set
- Molecule written as: smiles
- Settings: {'forward_weight': 0.6244067519636624, 'gnn_lr': 0.0022123322991714238, 'shift_dropout': 0.4109671816250754}
- Researcher: antigravity:gemini-4-neon
