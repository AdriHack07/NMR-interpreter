# Work out how many hydrogens each peak stands for, before guessing a molecule

Your idea, run on 20261231.

## What was tried

Explicitly predicting formula-constrained per-peak and exchangeable hydrogen counts via a dual-regime Transformer plus exact forward-backward DP before building and scoring molecules will narrow the NMRShiftDB2 shift-only gap while improving isomer discrimination on full spectra.

Single mechanism tested: two-stage hydrogen-count-first elucidation targeting the NMRShiftDB2 shift-only gap (0.215 vs 0.502 on NMRTrans) and regioisomer/functional-isomer disambiguation. Stage 1 (PeakHCountPredictor) predicts per-peak H-count distributions and unobserved exchangeable-H counts, trained on both intact and shift-masked integrated spectra plus RDKit regional H-sum supervision on all spectra, then runs exact forward-backward + Viterbi DP enforcing sum(h_i) + h_exch = H_formula and h_exch <= 2N+O+S (with NMRShiftDB2 collapsed n_atoms symmetry multiplicity prior). Stage 2 uses Stage-1 H-counts before candidate construction to drive H-count-weighted KDE dual-encoder retrieval, R-group/scaffold selection, candidate pre-filtering, forward ProtonShiftGNN 1D EMD scoring, and direct per-peak/exchangeable H-count posterior marginal log-likelihood, followed by Round-2 regioisomer refinement, is_sane filtering, training-skeleton exclusion, and 2D InChIKey deduplication. SEARCH_SPACE has 3 high-leverage hyperparameters: hcount_weight, emd_weight, mask_prob. (self-bond AddBond guard fixed)

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 4.9% of the time, and was somewhere in its five guesses 8.9% of the time.

When it was wrong, its closest guess was loosely related (0.35 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (loosely related (0.35 similarity) against not much like it (0.24 similarity)).

## Chemistry check

Every molecule it proposed was chemically possible. Nothing was thrown away.

## Details, if you want them

- Model: `peak_hcount_first_gnn_elucidator`
- Spectrum given to it as: peak_set
- Molecule written as: smiles
- Settings: {'emd_weight': 1.6167715184133713, 'hcount_weight': 1.4987430025931732, 'mask_prob': 0.5406523508799952}
- Researcher: antigravity:gemini-4-neon
