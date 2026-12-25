# Tell the model which protons are neighbours, not just where they are

Your idea, run on 20261222.

## What was tried

Encoding a 1H NMR peak list as an explicit proton J-coupling graph with an edge-conditioned GNN and using its predicted substructure fingerprints and spin-system topology to drive exact-formula de novo fragment assembly, regioisomer migration, formula-bridging scaffold editing, and 2D proton-graph verification will emit novel unseen molecules with non-zero 2D top-5 accuracy while keeping 100% formula match.

Explicitly constructs the proton J-coupling graph from reciprocal J-values (Gaussian J-RBFs, match confidence, unambiguity, connected spin-system component node features, and ethyl/isopropyl/para/ortho/meta/alkene edge motif indicators) alongside shift-adjacency edges, a virtual global formula/IHD node, and 32% J/multiplicity dropout during training so the same PyTorch edge-conditioned MPNN generalizes to both NMRTrans and J-free NMRShiftDB2 spectra. Never retrieves training molecules verbatim (excludes training 2D skeletons); instead synthesizes novel, exact-formula structures via 2-fragment (A-B) assembly with dummy-free interior Morgan bit scoring, 3-fragment core-and-caps (A-L-B) assembly, ring-prioritized regioisomer substituent migration, and formula-bridging scaffold editing for unseen formulas, then reranks candidates by joint GNN expected probabilistic Tanimoto, RDKit 2D symmetry-collapsed proton coupling graph verification, and Shoolery+empirical 1D Wasserstein shift alignment.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 5.1% of the time, and was somewhere in its five guesses 10.5% of the time.

When it was wrong, its closest guess was loosely related (0.37 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (loosely related (0.37 similarity) against not much like it (0.24 similarity)).

## Details, if you want them

- Model: `j_coupling_graph_generator`
- Spectrum given to it as: peak_set
- Molecule written as: smiles
- Settings: {'j_tolerance_hz': 0.6206279007716218, 'hidden': 192, 'n_layers': 2, 'learning_rate': 0.0022887223786380744, 'graph_weight': 0.15131664101591286, 'shift_weight': 0.2132087704997072, 'temperature': 0.051787276034600475}
- Researcher: antigravity:gemini-4-neon
