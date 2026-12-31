# Say how sure it is, for each of the five guesses

Your idea, run on 20261231.

## What was tried

Fitting a factored open-world probability calibrator (spectrum-level top-5 hit probability times regime-specific conditional softmax temperature, refined via out-of-fold monotone Platt scaling) strictly on a 2D-skeleton-disjoint held-out split will substantially reduce calibration error (ECE and Brier) across both NMRTrans and shift-only NMRShiftDB2 spectra while mathematically preserving the base hybrid GNN elucidator top-5 ranking accuracy.

Single mechanism tested: strictly 2D-skeleton-disjoint held-out factored probability calibration P(c_i = true | S) = recal(q(S) * softmax(s_i / T_regime)), combining an L2-regularized open-world top-5 presence logistic model q(S) (using shift-only regime, heavy-atom size, IHD, forward shift error, chemistry consistency, top1-top2 margin, pool entropy, pool size, and seed similarity) with regime-specific conditional temperatures (T_full, T_shift) and 5-fold out-of-fold monotone Platt refinement. Because q(S) > 0 is shared per spectrum and Platt slope > 0, top-5 ranking order is mathematically invariant (zero accuracy drop). Targets calibration reliability (ECE/Brier) across both full NMRTrans and shift-only NMRShiftDB2 regimes and across molecular sizes (<=10 to >20 HA), where raw neural softmaxes overconfidently assume P(true in top-5) = 1. Base elucidator pairs a 3-layer relational GNN forward 1H shift predictor (Chamfer + symmetry-aware 1D EMD) and roughed-up dual encoder with 2-round novel constitutional isomer mutation and fragment recombination.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 5.1% of the time, and was somewhere in its five guesses 10.1% of the time.

When it was wrong, its closest guess was not much like it (0.33 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (not much like it (0.33 similarity) against not much like it (0.24 similarity)).

## Chemistry check

Every molecule it proposed was chemically possible. Nothing was thrown away.

## Details, if you want them

- Model: `heldout_calibrated_gnn_elucidator`
- Spectrum given to it as: rich_peak_graph
- Molecule written as: smiles
- Settings: {'fwd_weight': 0.9360168799091559, 'chem_weight': 0.6006325564606937, 'rough_prob': 0.49110535042865755, 'cal_l2': 1.7938765314486504}
- Researcher: antigravity:gemini-4-neon
