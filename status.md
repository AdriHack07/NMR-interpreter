# Research loop status

Written 2026-12-31T14:48:43+0100 on Adrien's machine.

## Where it stands

- 40 runs so far, 23 of them scored (2 rejected, 11 broken).
- Best top-5 (2D) on the frozen test set: 37.62%, by `roughed_up_spectra_gnn_elucidator`.
- Niches with a scored model: 10.
- Ideas waiting: 8 of Adrien's, 3 of the researcher's own.
- **Waiting for Adrien:** harness changes `20261229-153841-add_crossover_run_to_cross_breed_top_mod`, `20261229-161354-repair_rejected_or_crashing_models_once` passed review and have not been applied. Nothing applies itself.
- Scored on a sample only, worth confirming on the whole test set: `j_coupling_graph_generator`, `spectral_patch_selfies_transformer`, `lorentzian_multichannel_beam_elucidator`, `j_bias_peak_transformer_elucidator`, `spin_verified_crossover_elucidator`, `rag_motif_seq2seq_elucidator`

## The driver

- Cycles completed: 1 (1 model runs, 0 harness runs).
- Started: 2026-12-31T14:14:01; last step finished: 2026-12-31T14:48:32.
- Failures in a row right now: 1.
- Times it waited for quota: 0.
- **Stopped** at 2026-12-31T14:48:43: reached the 1 cycles asked for. Restart it with the same command; it picks up where it left off.

## Best models

- `roughed_up_spectra_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.372 top5=0.272 tanimoto=0.560 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 scorer=v3 (sample, not confirmed)
- `scaffold_piecewise_aliphatic_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.356 top5=0.262 tanimoto=0.550 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 scorer=v3 (sample, not confirmed)
- `proton_env_shifts_only_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.267 top5=0.207 tanimoto=0.476 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 scorer=v3 (sample, not confirmed)

## The last few runs

- `peak_hcount_first_gnn_elucidator`: broken in 2006s — adrien/nmr-interpreter/src/nmr/eval/evaluate.py", line 246, in evaluate
    for record, candidates in _batched_predictio
- `roughed_up_spectra_gnn_elucidator`: scored in 4512s — top5_2d=0.372, score=0.3726
- `proton_env_shifts_only_gnn_elucidator`: scored in 4652s — top5_2d=0.267, score=0.2677
- `scaffold_piecewise_aliphatic_gnn_elucidator`: scored in 5212s — top5_2d=0.356, score=0.3568
- `no_proposal_20261227-190325`: skipped in 3s — antigravity:gemini-4-neon is out of quota for this window: your subscription to increase your limits. Resets in 44h17m53
- `no_proposal_20261227-190317`: skipped in 4s — antigravity:gemini-4-neon is out of quota for this window: your subscription to increase your limits. Resets in 44h18m0s
- `no_proposal_20261227-190303`: skipped in 10s — antigravity:gemini-4-neon is out of quota for this window: your subscription to increase your limits. Resets in 44h18m7s
- `no_proposal_20261227-184702`: skipped in 905s — antigravity:gemini-4-neon is out of quota for this window: ur subscription to increase your limits. Resets in 44h19m17s.

---

Beside this file: `results/notebook.jsonl`, `results/leaderboard.jsonl`, `ideas/reports/` and `console-tail.txt`. The commit is built out of a fixed list of paths, so no model file and no harness patch can reach this branch.
