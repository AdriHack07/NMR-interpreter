# Research loop status

Written 2026-12-25T19:49:55+0100 on Adrien's machine.

## Where it stands

- 17 runs so far, 7 of them scored (2 rejected, 8 broken).
- Best top-5 (2D) on the frozen test set: 22.53%, by `j_bias_peak_transformer_elucidator`.
- Niches with a scored model: 7.
- Ideas waiting: 0 of Adrien's, 0 of the researcher's own.
- Scored on a sample only, worth confirming on the whole test set: `j_coupling_graph_generator`, `spectral_patch_selfies_transformer`, `lorentzian_multichannel_beam_elucidator`, `j_bias_peak_transformer_elucidator`

## The driver

- Cycles completed: 0 (0 model runs, 0 harness runs).
- Started: 2026-12-25T19:49:55; last step finished: .
- Failures in a row right now: 0.
- Times it waited for quota: 0.

## Best models

- `j_bias_peak_transformer_elucidator` (peak_setxsmilesxtransformer): top5_2d=0.225 top5=0.166 tanimoto=0.455 formula=1.00 valid=1.00 novel=1.00 coverage=0.98 n=4000 (sample, not confirmed)
- `lorentzian_multichannel_beam_elucidator` (lorentzian_gridxsmilesxhybrid): top5_2d=0.182 top5=0.138 tanimoto=0.409 formula=1.00 valid=1.00 novel=1.00 coverage=0.97 n=4000 (sample, not confirmed)
- `spectral_patch_selfies_transformer` (binned_gridxselfiesxtransformer): top5_2d=0.159 top5=0.127 tanimoto=0.393 formula=1.00 valid=1.00 novel=1.00 coverage=0.96 n=4000 (sample, not confirmed)
- `j_coupling_graph_generator` (peak_setxsmilesxgnn): top5_2d=0.132 top5=0.105 tanimoto=0.366 formula=1.00 valid=1.00 novel=1.00 coverage=0.95 n=4000 (sample, not confirmed)
- `shift_fragment_assembler` (peak_setxsmilesxfragment_statistics): top5_2d=0.000 top5=0.000 tanimoto=0.267 formula=1.00 valid=1.00 novel=n/a coverage=0.82 n=2000 (scorer v1, not comparable)

## The last few runs

- `j_bias_peak_transformer_elucidator`: scored in 3808s — top5_2d=0.225, score=0.2257
- `lorentzian_multichannel_beam_elucidator`: scored in 4014s — top5_2d=0.182, score=0.1827
- `no_proposal_20261222-204058`: broken in 2400s — agy did not answer within 2400s
- `spectral_patch_selfies_transformer`: scored in 3162s — top5_2d=0.159, score=0.1594
- `j_coupling_graph_generator`: scored in 2339s — top5_2d=0.132, score=0.1326
- `-`: broken in 0s — no usable proposal: Command '['agy', '-p', 'You are the researcher on a project that predicts a molecule\'s structure fr
- `-`: broken in 0s — no usable proposal: Command '['agy', '-p', 'You are the researcher on a project that predicts a molecule\'s structure fr
- `deepsets_fingerprint_ranker`: rejected in 0s — the code calls compile(), which is not allowed; the code calls compile(), which is not allowed; the code calls compile()

---

Beside this file: `results/notebook.jsonl`, `results/leaderboard.jsonl`, `ideas/reports/` and `console-tail.txt`. The commit is built out of a fixed list of paths, so no model file and no harness patch can reach this branch.
