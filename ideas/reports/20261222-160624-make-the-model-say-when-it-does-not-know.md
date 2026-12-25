# Make the model say when it does not know

Your idea, run on 20261222.

## What was tried

Adding a learned open-set 'none of these' abstention class calibrated via molecule-grouped out-of-fold validation on top of a multi-scale Lorentzian and neural Morgan-fingerprint retriever will substantially improve probability calibration without losing top-1, top-5, or Tanimoto accuracy, while strongly outperforming the fragment-assembly and n-gram baselines.

Combines multi-scale Lorentzian 1H NMR grids (fine/medium/coarse plus 4 multiplicity channels), symmetric weighted 1D Chamfer peak-shift reranking, molecular formula compatibility, and a CPU-fast PyTorch MLP predicting 512-bit Morgan fingerprints. Reserves probability mass P(none of these) = 1 - sum_k P(c_k) through a 6-class softmax calibrated on molecule-grouped open-set (held-out molecules labeled 'none of these') and replicate/shift-perturbed closed-set queries using out-of-fold fingerprint predictions; because abstention multiplies all top-k candidates by the same positive factor, top-1/top-5/Tanimoto rankings are strictly preserved.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 0% of the time, and was somewhere in its five guesses 0% of the time.

When it was wrong, its closest guess was loosely related (0.38 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (loosely related (0.38 similarity) against not much like it (0.24 similarity)).

## Details, if you want them

- Model: `abstain_lorentzian_retriever`
- Spectrum given to it as: lorentzian_grid
- Molecule written as: smiles
- Settings: {'learning_rate': 0.0014831524428792699, 'hidden': 365, 'fp_weight': 0.27103605819788695, 'formula_bonus': 0.3132680896120029, 'open_set_prior': 0.214152878208228, 'abstain_bias': 1.414169459417783}
- Researcher: antigravity:gemini-4-neon-high
