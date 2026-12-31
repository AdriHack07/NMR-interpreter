# Research loop status

Written 2026-12-31T19:21:48+0100 on Adrien's machine.

## Where it stands

- 45 runs so far, 28 of them scored (2 rejected, 11 broken).
- Best top-5 (2D) on the frozen test set: 40.77%, by `pool_4models`.
- Niches with a scored model: 12.
- Ideas waiting: 4 of Adrien's, 3 of the researcher's own.
- **Waiting for Adrien:** harness changes `20261229-153841-add_crossover_run_to_cross_breed_top_mod`, `20261229-161354-repair_rejected_or_crashing_models_once` passed review and have not been applied. Nothing applies itself.
- Scored on a sample only, worth confirming on the whole test set: `j_coupling_graph_generator`, `spectral_patch_selfies_transformer`, `lorentzian_multichannel_beam_elucidator`, `j_bias_peak_transformer_elucidator`, `spin_verified_crossover_elucidator`, `rag_motif_seq2seq_elucidator`

## The driver

- Cycles completed: 5 (5 model runs, 0 harness runs).
- Started: 2026-12-31T14:14:01; last step finished: 2026-12-31T19:21:33.
- Failures in a row right now: 0.
- Times it waited for quota: 0.
- **Stopped** at 2026-12-31T19:21:48: reached the 5 cycles asked for. Restart it with the same command; it picks up where it left off.

## Best models

- `pool_4models` (pooled_predictionsxsmilesxensemble): top5_2d=0.408 top5=0.303 tanimoto=0.599 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `roughed_up_spectra_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.372 top5=0.272 tanimoto=0.560 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 scorer=v3 (sample, not confirmed)
- `scaffold_piecewise_aliphatic_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.356 top5=0.262 tanimoto=0.550 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 scorer=v3 (sample, not confirmed)
- `forward_verified_cycle_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.269 top5=0.235 tanimoto=0.474 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.96 n=4000 scorer=v3 (sample, not confirmed)
- `proton_env_shifts_only_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.267 top5=0.207 tanimoto=0.476 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 scorer=v3 (sample, not confirmed)

## The last few runs

- `peak_curve_dualview_gnn_elucidator`: scored in 2158s — top5_2d=0.088, score=0.0881
- `pool_4models`: scored in 11s — top5_2d=0.408, score=0.4084
- `forward_verified_cycle_gnn_elucidator`: scored in 2454s — top5_2d=0.269, score=0.2692
- `skeleton_first_stereo_detail_gnn_elucidator`: scored in 2142s — top5_2d=0.111, score=0.1116
- `peak_hcount_first_gnn_elucidator`: scored in 774s — top5_2d=0.111, score=0.1114
- `peak_hcount_first_gnn_elucidator`: broken in 2006s — adrien/nmr-interpreter/src/nmr/eval/evaluate.py", line 246, in evaluate
    for record, candidates in _batched_predictio
- `roughed_up_spectra_gnn_elucidator`: scored in 4512s — top5_2d=0.372, score=0.3726
- `proton_env_shifts_only_gnn_elucidator`: scored in 4652s — top5_2d=0.267, score=0.2677

---

Beside this file: `results/notebook.jsonl`, `results/leaderboard.jsonl`, `ideas/reports/` and `console-tail.txt`. The commit is built out of a fixed list of paths, so no model file and no harness patch can reach this branch.
