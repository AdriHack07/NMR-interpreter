# Train on roughed-up copies of the clean spectra

Your idea, run on 20261231.

## What was tried

Training every stage of the spectral-bank GNN elucidator at full 256-molecule throughput on both clean originals and realistically roughed-up copies (dropped J-values and multiplicities, vectorized close-peak merging within 0.04-0.22 ppm, and global plus regional solvent shift drift), paired with a 4-view clean-teacher-distilled residual shift refiner, centroid-merged spectral bank and forward verification, and hard is_sane filtering, will raise real NMRShiftDB2 top-5 accuracy while maintaining or improving clean NMRTrans accuracy under scorer v3.

Directly implements the chemist's roughed-up-spectra idea on top of spectral_bank_mult_emd_gnn_elucidator while complying with scorer v3: (1) vectorized 2-pass adjacent close-peak coalescence + global solvent offset + regional polarity tilt + exchangeable drop before merging + J/mult stripping across 5 roughened regimes (modes 0-3 full NMRShiftDB2 wipeout plus mode 4 intermediate J-dropped/unresolved-m bridge); (2) full-throughput bs=256 Stage-1 training (58% clean + 42% roughed-up) preserving full unique-molecule coverage and 256-way CLIP negatives; (3) upgraded 2-layer residual _RoughedShiftRefiner + Stage-2 GNN CLIP/ColBERT trained across 4 diverse roughed-up views and Stage-3 calibrator trained across 3 roughed-up views; (4) centroid-merged 48-bin empirical spectral bank queried across 5 solvent offsets (-0.22..+0.22 ppm), centroid-merged forward densities with +/-0.29 ppm offset search, and hard nmr.chem.sanity.is_sane filtering before top-5 selection.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 16.5% of the time, and was somewhere in its five guesses 27.2% of the time.

When it was wrong, its closest guess was loosely related (0.56 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (loosely related (0.56 similarity) against not much like it (0.24 similarity)).

## Chemistry check

Every molecule it proposed was chemically possible. Nothing was thrown away.

## Details, if you want them

- Model: `roughed_up_spectra_gnn_elucidator`
- Spectrum given to it as: peak_set
- Molecule written as: smiles
- Settings: {'learning_rate': 0.0036622112113419646, 'gnn_clip_weight': 1.5433541515048306, 'colbert_weight': 1.2212435192322397, 'fwd_emd_weight': 3.3814182280978278, 'tight_falsify_weight': 0.5067522757553947, 'merge_max_ppm': 0.18875364678399936}
- Researcher: antigravity:gemini-4-neon
