# Research loop status

Written 2026-12-26T15:17:32+0100 on Adrien's machine.

## Where it stands

- 25 runs so far, 14 of them scored (2 rejected, 9 broken).
- Best top-5 (2D) on the frozen test set: 34.08%, by `symgroup_colbert_cal_gnn_elucidator`.
- Niches with a scored model: 9.
- Ideas waiting: 0 of Adrien's, 0 of the researcher's own.
- Scored on a sample only, worth confirming on the whole test set: `j_coupling_graph_generator`, `spectral_patch_selfies_transformer`, `lorentzian_multichannel_beam_elucidator`, `j_bias_peak_transformer_elucidator`, `spin_verified_crossover_elucidator`, `rag_motif_seq2seq_elucidator`

## Best models

- `symgroup_colbert_cal_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.341 top5=0.252 tanimoto=0.537 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `colbert_coadapt_gnn_peak_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.312 top5=0.225 tanimoto=0.523 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `dual_view_gnn_clip_peak_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.303 top5=0.224 tanimoto=0.514 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `spin_ot_gw_gnn_elucidator` (peak_setxsmilesxgnn): top5_2d=0.297 top5=0.222 tanimoto=0.507 formula=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 (sample, not confirmed)
- `gnn_forward_peak_transformer_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.269 top5=0.200 tanimoto=0.490 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)

## The last few runs

- `grid_residual_selfies_search`: broken in 4212s — Traceback (most recent call last):
  File "~/Documents/NMR-interpreter/src/nmr/agent/loop.py", line 262, in run_once
   
- `spin_ot_gw_gnn_elucidator`: scored in 8543s — top5_2d=0.297, score=0.2978
- `symgroup_colbert_cal_gnn_elucidator`: scored in 8019s — top5_2d=0.341, score=0.3413
- `colbert_coadapt_gnn_peak_elucidator`: scored in 6708s — top5_2d=0.312, score=0.3128
- `dual_view_gnn_clip_peak_elucidator`: scored in 5921s — top5_2d=0.303, score=0.3038
- `gnn_forward_peak_transformer_elucidator`: scored in 4931s — top5_2d=0.269, score=0.2692
- `rag_motif_seq2seq_elucidator`: scored in 3194s — top5_2d=0.024, score=0.0242
- `spin_verified_crossover_elucidator`: scored in 8715s — top5_2d=0.194, score=0.1947

---

Beside this file: `results/notebook.jsonl`, `results/leaderboard.jsonl`, `ideas/reports/` and `console-tail.txt`. The commit is built out of a fixed list of paths, so no model file and no harness patch can reach this branch.
