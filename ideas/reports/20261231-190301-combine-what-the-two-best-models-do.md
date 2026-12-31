# Combine what the two best models do

Your idea, run on 20261231.

## What was tried

Fusing a discrete peak-and-coupling graph encoder with a multi-channel continuous Lorentzian whole-curve 1D-CNN encoder, trained jointly with roughed-up shift-only augmentation and differentiable forward Lorentzian curve verification while pulling seeds and beam survivors from both views, will improve top5_2d on shift-only NMRShiftDB2 spectra and crowded >20 HA molecules where discrete peak-graph and continuous curve views are complementary.

Single mechanism tested: dual-view spectral fusion combining a discrete peak-and-coupling graph transformer (View 1: symmetry-collapsed peaks, J-values, reciprocal J-coupling edges, spin motifs) with a 5-channel continuous Lorentzian whole-curve dilated 1D-CNN (View 2: multiplet-split fine curve, regime-invariant unweighted environment curve, broad regional envelope, coupling-density curve, signed singlet-vs-multiplet curve), joined by gated fusion, roughed-up shift-only training augmentation, differentiable forward Lorentzian curve verification (integrated vs CanonicalRankAtoms symmetry-weighted environment), and view-diverse seed retrieval + 2-round formula-exact isomer/fragment beam search. Targets the NMRShiftDB2 shift-only gap (0.215) and >20 HA crowded-spectrum recall (0.262). SEARCH_SPACE tunes 3 high-leverage parameters: curve_weight, rough_prob, and forward_weight.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 3.1% of the time, and was somewhere in its five guesses 7.5% of the time.

When it was wrong, its closest guess was not much like it (0.31 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (not much like it (0.31 similarity) against not much like it (0.24 similarity)).

## Chemistry check

Every molecule it proposed was chemically possible. Nothing was thrown away.

## Details, if you want them

- Model: `peak_curve_dualview_gnn_elucidator`
- Spectrum given to it as: rich_peak_graph
- Molecule written as: smiles
- Settings: {'curve_weight': 0.46879360563134626, 'rough_prob': 0.5567092003128319, 'forward_weight': 0.5354651042004117}
- Researcher: antigravity:gemini-4-neon
