# Research loop status

Written 2027-01-02T15:00:17+0100 on Adrien's machine.

## Where it stands

- 61 runs so far, 42 of them scored (2 rejected, 13 broken).
- Best top-5 (2D) on the frozen test set: 42.62%, by `pool_diverse8_mps_shift`.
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

- `pool_diverse8_mps_shift` (pooled_predictionsxsmilesxensemble): top5_2d=0.426 top5=0.310 tanimoto=0.603 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `pool_diverse7_mps_chem` (pooled_predictionsxsmilesxensemble): top5_2d=0.422 top5=0.307 tanimoto=0.601 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `pool_5models_chem_fe` (pooled_predictionsxsmilesxensemble): top5_2d=0.416 top5=0.307 tanimoto=0.604 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `pool_4models` (pooled_predictionsxsmilesxensemble): top5_2d=0.408 top5=0.303 tanimoto=0.599 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)
- `pool_8models_v3` (pooled_predictionsxsmilesxensemble): top5_2d=0.404 top5=0.296 tanimoto=0.591 formula=1.00 sane=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3 (sample, not confirmed)

## The last few runs

- `pool_diverse8_mps_shift`: scored in 12s — top5_2d=0.426, score=0.4269
- `mps_shift_generalizer_elucidator`: scored in 2980s — top5_2d=0.378, score=0.3781
- `no_proposal_20270102-133457`: broken in 0s — TypeError: Proposal.__init__() got an unexpected keyword argument 'name'
- `pool_diverse7_mps_chem`: scored in 12s — top5_2d=0.422, score=0.4224
- `mps_clean_bank_chem_elucidator`: scored in 3009s — top5_2d=0.395, score=0.3953
- `pool_8models_v3`: scored in 13s — top5_2d=0.404, score=0.4046
- `roughed_beam_scaffold_aliph_elucidator`: scored in 3277s — top5_2d=0.337, score=0.3378
- `tri_reading_consensus_pool_elucidator`: scored in 2484s — top5_2d=0.035, score=0.0355

---

Beside this file: `results/notebook.jsonl`, `results/leaderboard.jsonl`, `ideas/reports/` and `console-tail.txt`. The commit is built out of a fixed list of paths, so no model file and no harness patch can reach this branch.
