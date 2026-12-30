# A model that works from proton environments alone, not from integrations

Your idea, run on 20261231.

## What was tried

Training and running the entire spectrum encoder, forward 1H-shift GNN, spectral bank, and calibrated verifier strictly on the list of distinct chemical shifts (discarding integrations, multiplicities, J-couplings, peak widths, and solvent metadata at the input boundary) will eliminate the NMRTrans-to-NMRShiftDB2 domain shift and substantially improve top5_2d on real NMRShiftDB2 spectra, while scoring lower on clean NMRTrans where integrations and J-couplings are intentionally withheld.

Strict distinct-shifts-only proton-environment elucidator (verified bit-for-bit invariant to n_h, multiplicity, j_values, width, solvent, and field_mhz). Deduplicates shifts within 0.02 ppm; trains a dedicated 3-layer shift-geometry Set Transformer + 6-channel unit-density/CDF CNN with pure shift-space augmentation (solvent offset jitter, local noise, diastereotopic split, overlap merge, partial dropout) and symmetry-compression features (K / formula_H); trains a 50-d Hammett/Shoolery 4-hop Forward GNN with unit-environment pooling, global+regional unit-shift EMD and cosine losses, differentiable bidirectional soft-Chamfer shift loss, unified CLIP, and uniform-weight bilateral/bijective ColBERT; retrieves from a 5-offset 64-bin unit-shift spectral bank; verifies candidates with a 19-feature integration-free context-gated calibrated verifier (continuous solvent-offset alignment, adaptive exchangeable-H inclusion, diastereotopic CH2-aware 1-to-1 matching, worst-peak falsification, 4-region asymmetric environment-count consistency); and filters final candidates through nmr.chem.sanity.is_sane for 100% Scorer-v3 sanity compliance.

## What happened

Out of every spectrum in the frozen test set, the right molecule was the model's first guess 12.5% of the time, and was somewhere in its five guesses 20.7% of the time.

When it was wrong, its closest guess was loosely related (0.48 similarity) to the real molecule.

Still no exact hits, but its wrong answers are closer to the truth than before (loosely related (0.48 similarity) against not much like it (0.24 similarity)).

## Chemistry check

Every molecule it proposed was chemically possible. Nothing was thrown away.

## Details, if you want them

- Model: `proton_env_shifts_only_gnn_elucidator`
- Spectrum given to it as: peak_set
- Molecule written as: smiles
- Settings: {'learning_rate': 0.0036084300762191397, 'gnn_clip_weight': 1.6433541515048307, 'colbert_weight': 1.251381688035822, 'fwd_emd_weight': 3.144883182996897}
- Researcher: antigravity:gemini-4-neon
