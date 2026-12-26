# Research loop status

Written 2026-12-27T00:37:36+0100 on Adrien's machine.

## Where it stands

- 29 runs so far, 17 of them scored (2 rejected, 10 broken).
- Best top-5 (2D) on the frozen test set: 36.25%, by `hammett_falsify_ctx_gnn_elucidator`.
- Niches with a scored model: 9.
- Ideas waiting: 0 of Adrien's, 0 of the researcher's own.
- Scored on a sample only, worth confirming on the whole test set: `j_coupling_graph_generator`, `spectral_patch_selfies_transformer`, `lorentzian_multichannel_beam_elucidator`, `j_bias_peak_transformer_elucidator`, `spin_verified_crossover_elucidator`, `rag_motif_seq2seq_elucidator`

## Best models

- `hammett_falsify_ctx_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.362 top5=0.269 tanimoto=0.550 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `shoolery_chamfer_spin_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.342 top5=0.252 tanimoto=0.542 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `symgroup_colbert_cal_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.341 top5=0.252 tanimoto=0.537 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `ot_spin_cal_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.327 top5=0.242 tanimoto=0.526 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `colbert_coadapt_gnn_peak_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.312 top5=0.225 tanimoto=0.523 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)

## The last few runs

- `shoolery_chamfer_spin_gnn_elucidator`: scored in 11051s — top5_2d=0.342, score=0.3428
- `hammett_falsify_ctx_gnn_elucidator`: scored in 9997s — top5_2d=0.362, score=0.3631
- `ot_spin_cal_gnn_elucidator`: scored in 9935s — top5_2d=0.327, score=0.3270
- `no_proposal_20261226-151822`: broken in 2400s — agy did not answer within 2400s
- `grid_residual_selfies_search`: broken in 4212s — Traceback (most recent call last):
  File "~/Documents/NMR-interpreter/src/nmr/agent/loop.py", line 262, in run_once
   
- `spin_ot_gw_gnn_elucidator`: scored in 8543s — top5_2d=0.297, score=0.2978
- `symgroup_colbert_cal_gnn_elucidator`: scored in 8019s — top5_2d=0.341, score=0.3413
- `colbert_coadapt_gnn_peak_elucidator`: scored in 6708s — top5_2d=0.312, score=0.3128

---

Beside this file: `results/notebook.jsonl`, `results/leaderboard.jsonl`, `ideas/reports/` and `console-tail.txt`. The commit is built out of a fixed list of paths, so no model file and no harness patch can reach this branch.
