# Go after the big molecules — that is where nearly all the misses are

Your idea, run on 20261230.

## What was tried

Predicting skeleton size, ring counts, and Murcko-scaffold fingerprints first to drive piece-wise 0/1/2/3-substituent scaffold decoration and same-scaffold bank re-capping—combined with 3-sub-band crowded-aliphatic verification, aliphatic-residual local edits, hard chemistry sanity filtering, and aliphatic-distinct top-5 guess allocation—will substantially improve top5_2d on >20 heavy-atom molecules while maintaining 100% Scorer-v3 sane_candidate_rate.

Built specifically for Adrien's >20 heavy-atom big-molecule idea (report heavy_atoms strata >20 alongside <=10, 11-15, 16-20 and sane_candidate_rate). Diagnostic on validation >20 HA molecules showed 77.6% share an exact Murcko scaffold with training molecules (97.4% within |delta HA|<=4, median scaffold HA ratio 0.79) and 79% have 3-8 ring-exit bonds. Adds: (1) size-weighted (>20 HA upweighted) clean+shift-distilled _SkeletonScaffoldHead predicting ring count (0..6+), aromatic/aliphatic ring counts (0..4+), scaffold HA fraction, and 512-bit Murcko-scaffold FP; (2) full Murcko-scaffold bank index with H-replacing sub-formula matching (supporting F/Cl/Br/I/CN/CF3/NO2) for sequential 0/1/2/3-piece decoration via O(small) half-HA bucketing plus same-scaffold bank 1-cut/2-cut re-capping; (3) 3-sub-band crowded-aliphatic (0.38-1.96, 1.89-3.40, 3.32-5.58 ppm) cosine/EMD + tight aliphatic peak matching and dedicated C3-C6 alkyl/alkoxy/heteroalkyl isomerization, aliphatic-priority migration, and saturated ring expand/contract; (4) nmr.chem.sanity.is_sane filtering and aliphatic-distinct allocation for slots 4-5 on crowded >20 HA spectra.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 16.2% of the time, and was somewhere in its five guesses 26.2% of the time.

When it was wrong, its closest guess was loosely related (0.55 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (loosely related (0.55 similarity) against not much like it (0.24 similarity)).

## Chemistry check

Every molecule it proposed was chemically possible. Nothing was thrown away.

## Details, if you want them

- Model: `scaffold_piecewise_aliphatic_gnn_elucidator`
- Spectrum given to it as: peak_set
- Molecule written as: smiles
- Settings: {'learning_rate': 0.003666240108502143, 'gnn_clip_weight': 1.5218352148675887, 'colbert_weight': 1.1911053504286575, 'fwd_emd_weight': 3.354174068947983, 'aliph_sub_weight': 0.48946191973556186, 'topo_weight': 0.24334305809066498, 'aliph_slot_margin': 0.21251046535152313}
- Researcher: antigravity:gemini-4-neon
