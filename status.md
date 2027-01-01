# Research loop status

Written 2027-01-01T03:12:31+0100 on Adrien's machine.

## Where it stands

- 55 runs so far, 37 of them scored (2 rejected, 12 broken).
- Best top-5 (2D) on the frozen test set: 41.62%, by `pool_5models_chem_fe`.
- Niches with a scored model: 12.
- Ideas waiting: 1 of Adrien's, 3 of the researcher's own.
- **Waiting for Adrien:** harness changes `20261229-153841-add_crossover_run_to_cross_breed_top_mod`, `20261229-161354-repair_rejected_or_crashing_models_once`, `20261231-233128-record_per_phase_timings_in_notebook_ent`, `20270101-025749-record_per_phase_timings_for_every_run` passed review and have not been applied. Nothing applies itself.
- Scored on a sample only, worth confirming on the whole test set: `j_coupling_graph_generator`, `spectral_patch_selfies_transformer`, `lorentzian_multichannel_beam_elucidator`, `j_bias_peak_transformer_elucidator`, `spin_verified_crossover_elucidator`, `rag_motif_seq2seq_elucidator`

## The driver

- Cycles completed: 16 (13 model runs, 3 harness runs).
- Started: 2026-12-31T14:14:01; last step finished: 2027-01-01T02:57:54.
- Failures in a row right now: 0.
- Times it waited for quota: 1.
- **Waiting for quota** right now; it comes back at 2027-01-05T15:21:20. Out of quota is not a failure: no run was recorded and no idea was used.
- Last error it survived: out of quota: antigravity:gemini-4-neon is out of quota for this window: our subscription to increase your limits. Resets in 108h8m49s.","status":"RESOURCE_EXHAUSTED","error_code":429,"code_kind":"http","retryable…

## Best models

- `pool_5models_chem_fe` (pooled_predictionsxsmilesxensemble): top5_2d=0.416 top5=0.307 tanimoto=0.604 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `pool_4models` (pooled_predictionsxsmilesxensemble): top5_2d=0.408 top5=0.303 tanimoto=0.599 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `roughed_up_spectra_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.372 top5=0.272 tanimoto=0.560 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 scorer=v3 (sample, not confirmed)
- `scaffold_piecewise_aliphatic_gnn_elucidator` (peak_setxsmilesxhybrid): top5_2d=0.356 top5=0.262 tanimoto=0.550 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 scorer=v3 (sample, not confirmed)
- `chem_spin_band_gnn_elucidator` (rich_peak_graphxsmilesxhybrid): top5_2d=0.354 top5=0.264 tanimoto=0.553 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 scorer=v3 (sample, not confirmed)

## The last few runs

- `roughed_beam_scaffold_aliph_elucidator`: scored in 3277s — top5_2d=0.337, score=0.3378
- `tri_reading_consensus_pool_elucidator`: scored in 2484s — top5_2d=0.035, score=0.0355
- `roughed_anchored_aliphatic_scaffold_elucidator`: scored in 4021s — top5_2d=0.321, score=0.3215
- `self_trained_pseudo_gnn_elucidator`: scored in 1958s — top5_2d=0.165, score=0.1651
- `roughed_stage4_scaffold_aliph_gnn_elucidator`: scored in 3568s — top5_2d=0.333, score=0.3330
- `heldout_calibrated_gnn_elucidator`: scored in 1823s — top5_2d=0.122, score=0.1221
- `roughed_scaffold_aliphatic_gnn_elucidator`: scored in 4289s — top5_2d=0.333, score=0.3330
- `pool_5models_chem_fe`: scored in 5s — top5_2d=0.416, score=0.4169

---

Beside this file: `results/notebook.jsonl`, `results/leaderboard.jsonl`, `ideas/reports/` and `console-tail.txt`. The commit is built out of a fixed list of paths, so no model file and no harness patch can reach this branch.
