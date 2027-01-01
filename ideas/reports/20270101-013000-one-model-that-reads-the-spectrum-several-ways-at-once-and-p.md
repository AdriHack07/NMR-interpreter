# One model that reads the spectrum several ways at once and pools the answers

Your idea, run on 20270101.

## What was tried

Reading each 1H NMR spectrum through three genuinely distinct encoders inside one model (discrete peak-list Transformer, continuous multi-channel Lorentzian 1D-CNN, and reciprocal J-coupling graph GNN), letting each reading independently propose its own top-5 novel candidates via formula-preserving graph search, and pooling with consensus boosting will improve single-model top5_2d by combining complementary recall while pushing multi-reading agreements to the top.

Single mechanism tested: tri-reading multi-view spectrum elucidation with independent per-reading top-5 generative proposals and consensus-vote pooling (directly implementing the chemist idea in one self-contained model). Targets both major failure slices: (1) NMRShiftDB2 shift-only gap via roughed-up training augmentation, an unweighted environment-density Lorentzian curve channel, and shift-proximity graph edges; (2) >20 HA recall via three independent reading-specific seed selections, near-formula seed repair, formula-preserving isomer edits, and formula-exact crossover. SEARCH_SPACE has 3 high-leverage knobs: rough_aug_prob, consensus_bonus, and fwd_weight.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 0.95% of the time, and was somewhere in its five guesses 2.9% of the time.

When it was wrong, its closest guess was not much like it (0.26 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (not much like it (0.26 similarity) against not much like it (0.24 similarity)).

## Chemistry check

Every molecule it proposed was chemically possible. Nothing was thrown away.

## Details, if you want them

- Model: `tri_reading_consensus_pool_elucidator`
- Spectrum given to it as: rich_peak_graph
- Molecule written as: smiles
- Settings: {'rough_aug_prob': 0.4695254015709299, 'consensus_bonus': 0.6148730881420726, 'fwd_weight': 0.2609671816250754}
- Researcher: antigravity:gemini-4-neon
