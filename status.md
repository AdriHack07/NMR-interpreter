# Research loop status

Written 2027-01-02T17:50:48+0100 on Adrien's machine.

## Where it stands

- 67 runs so far, 48 of them scored (2 rejected, 13 broken).
- Best top-5 (2D) on the frozen test set: 43.58%, by `moe_chem_routed_12experts_genverif`.
- Niches with a scored model: 15.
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

- `moe_chem_routed_12experts_genverif` (rich_peak_graphxsmilesxmoe): top5_2d=0.436 top5=0.317 tanimoto=0.609 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `moe_chem_routed_11experts` (rich_peak_graphxsmilesxmoe): top5_2d=0.432 top5=0.314 tanimoto=0.606 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `pool_diverse8_mps_shift` (pooled_predictionsxsmilesxensemble): top5_2d=0.426 top5=0.310 tanimoto=0.603 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `pool_diverse7_mps_chem` (pooled_predictionsxsmilesxensemble): top5_2d=0.422 top5=0.307 tanimoto=0.601 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `pool_5models_chem_fe` (pooled_predictionsxsmilesxensemble): top5_2d=0.416 top5=0.307 tanimoto=0.604 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)

## The last few runs

- `moe_chem_routed_12experts_genverif`: scored in 49s — top5_2d=0.436, score=0.4364
- `mps_generate_and_verify_elucidator`: scored in 896s — top5_2d=0.302, score=0.3023
- `moe_chem_routed_11experts`: scored in 40s — top5_2d=0.432, score=0.4326
- `mps_spin_graph_egat_elucidator`: scored in 3203s — top5_2d=0.307, score=0.3080
- `mps_formula_budget_seq2seq_generator`: scored in 379s — top5_2d=0.227, score=0.2277
- `mps_multiscale_convnext_elucidator`: scored in 3099s — top5_2d=0.326, score=0.3263
- `pool_diverse8_mps_shift`: scored in 12s — top5_2d=0.426, score=0.4269
- `mps_shift_generalizer_elucidator`: scored in 2980s — top5_2d=0.378, score=0.3781

---

Beside this file: `results/notebook.jsonl`, `results/leaderboard.jsonl`, `ideas/reports/` and `console-tail.txt`. The commit is built out of a fixed list of paths, so no model file and no harness patch can reach this branch.
