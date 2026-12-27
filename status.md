# Research loop status

Written 2026-12-27T19:03:28+0100 on Adrien's machine.

## Where it stands

- 36 runs so far, 20 of them scored (2 rejected, 10 broken).
- Best top-5 (2D) on the frozen test set: 37.62%, by `regional_atomcount_gnn_elucidator`.
- Niches with a scored model: 10.
- Ideas waiting: 0 of Adrien's, 0 of the researcher's own.
- Scored on a sample only, worth confirming on the whole test set: `j_coupling_graph_generator`, `spectral_patch_selfies_transformer`, `lorentzian_multichannel_beam_elucidator`, `j_bias_peak_transformer_elucidator`, `spin_verified_crossover_elucidator`, `rag_motif_seq2seq_elucidator`

## Best models

- `regional_atomcount_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.376 top5=0.274 tanimoto=0.562 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `spectral_bank_mult_emd_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.375 top5=0.275 tanimoto=0.560 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `hammett_falsify_ctx_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.362 top5=0.269 tanimoto=0.550 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `shoolery_chamfer_spin_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.342 top5=0.252 tanimoto=0.542 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `symgroup_colbert_cal_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.341 top5=0.252 tanimoto=0.537 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)

## The last few runs

- `no_proposal_20261227-190325`: skipped in 3s — antigravity:gemini-4-neon is out of quota for this window: your subscription to increase your limits. Resets in 44h17m53
- `no_proposal_20261227-190317`: skipped in 4s — antigravity:gemini-4-neon is out of quota for this window: your subscription to increase your limits. Resets in 44h18m0s
- `no_proposal_20261227-190303`: skipped in 10s — antigravity:gemini-4-neon is out of quota for this window: your subscription to increase your limits. Resets in 44h18m7s
- `no_proposal_20261227-184702`: skipped in 905s — antigravity:gemini-4-neon is out of quota for this window: ur subscription to increase your limits. Resets in 44h19m17s.
- `spectral_bank_mult_emd_gnn_elucidator`: scored in 10358s — top5_2d=0.375, score=0.3756
- `regional_atomcount_gnn_elucidator`: scored in 13336s — top5_2d=0.376, score=0.3768
- `wavelet_band_selfies_hybrid`: scored in 8861s — top5_2d=0.159, score=0.1594
- `shoolery_chamfer_spin_gnn_elucidator`: scored in 11051s — top5_2d=0.342, score=0.3428

---

Beside this file: `results/notebook.jsonl`, `results/leaderboard.jsonl`, `ideas/reports/` and `console-tail.txt`. The commit is built out of a fixed list of paths, so no model file and no harness patch can reach this branch.
