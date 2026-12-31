# Guess the skeleton first, then fill in the details

Your idea, run on 20261231.

## What was tried

Splitting elucidation into a stereochemistry-free bare-skeleton-first 2D stage followed by a dedicated Karplus-J and learned-prior stereochemistry resolution stage will improve both 2D connectivity recall on larger/shift-only molecules and stereochemical top-5 accuracy without wasting 2D top-5 slots on stereoisomer duplicates.

Mechanism: explicit two-stage bare-skeleton-first 2D elucidation (Stage 1 dual-regime spectrum-to-Murcko-skeleton retrieval + shift-guided R-group decoration, fragment recombination, and constitutional isomerization; Stage 2A physics-residual forward 1H NMR GNN with dual-regime OT/Chamfer loss + 2-round beam refinement) followed by Stage 2B stereochemistry resolution (Karplus 3J-HH E/Z + partial-spec candidates + learned scaffold/local chiral priors) applied only to the top-5 distinct 2D InChIKey winners. Targets: closing the 10-point top5_2d vs top5 stereochemistry gap (0.372 vs 0.272) and improving >20 HA and shift-only NMRShiftDB2 recall.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 4.4% of the time, and was somewhere in its five guesses 8.1% of the time.

When it was wrong, its closest guess was not much like it (0.32 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (not much like it (0.32 similarity) against not much like it (0.24 similarity)).

## Chemistry check

Every molecule it proposed was chemically possible. Nothing was thrown away.

## Details, if you want them

- Model: `skeleton_first_stereo_detail_gnn_elucidator`
- Spectrum given to it as: peak_set
- Molecule written as: smiles
- Settings: {'gnn_hidden': 130, 'gnn_lr': 0.0018743573721970545, 'rough_prob': 0.38127616337880776, 'stereo_prior_weight': 1.6322481512122238}
- Researcher: antigravity:gemini-4-neon
